/*
 * Every game port's entry point. The game supplies its translated functions (the
 * table engine/tools/port.py generates) and its overrides; the rest is shared.
 */

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <ctime>
#include <fcntl.h>
#include <filesystem>
#include <io.h>
#include <sys/stat.h>
#include <string>
#include <vector>

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <commdlg.h>

#include "ps2host/disc.h"
#include "ps2host/host.h"
#include "ps2host/run.h"
#include "ps2host/settings.h"

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif

extern const ps2host::FunctionEntry kGuestFunctions[];
extern const std::size_t kGuestFunctionCount;
extern const ps2host::OverlayEntry kGuestOverlays[];
extern const std::size_t kGuestOverlayCount;
#ifdef PS2HOST_PGO_GENERATE
extern "C" int __llvm_profile_write_file(void);   // PS2HOST_PGO=generate (LLVM's profile runtime)
#endif

/* The game's host implementations of guest functions (its port's overrides.cpp). */
void RegisterGameOverrides();

namespace {

/* The port is built for AVX2 (engine/host/CMakeLists.txt; the VU's lanes and
   the rest take its three-operand forms): a processor without it is told so
   rather than stopped by an illegal instruction somewhere. */
bool HasAvx2() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)) && defined(__AVX2__)
    int info[4];
    __cpuid(info, 0);
    if (info[0] < 7) return false;
    __cpuid(info, 1);
    const bool osxsave = (info[2] >> 27) & 1, avx = (info[2] >> 28) & 1;
    if (!osxsave || !avx) return false;
    if ((_xgetbv(0) & 6) != 6) return false;        // the OS saves the YMM registers
    __cpuidex(info, 7, 0);
    return (info[1] >> 5) & 1;
#else
    return true;
#endif
}

std::string g_log;     // the log a run started without arguments writes

#ifdef PS2HOST_GAME_EXECUTABLE
/* Whether `path` is an image of the game's disc: the executable it boots is
   the one the port was translated from (game.json's). */
bool IsGameDisc(const std::string& path) {
    ps2host::Disc disc;
    if (!disc.Open(path)) return false;
    std::string boot = disc.BootPath();
    const std::size_t semicolon = boot.find(';');
    if (semicolon != std::string::npos) boot.resize(semicolon);
    while (!boot.empty() && (boot[0] == '\\' || boot[0] == '/')) boot.erase(0, 1);
    return _stricmp(boot.c_str(), PS2HOST_GAME_EXECUTABLE) == 0;
}

/* The player's disc image, from a file dialog; "" if they cancel. */
std::string PickDisc() {
    char file[MAX_PATH] = {};
    OPENFILENAMEA dialog = {};
    dialog.lStructSize = sizeof dialog;
    dialog.lpstrFilter = "Disc images (*.iso; *.cue; *.bin)\0*.iso;*.cue;*.bin\0All files (*.*)\0*.*\0";
    dialog.lpstrFile = file;
    dialog.nMaxFile = MAX_PATH;
    dialog.lpstrTitle = "Choose your " PS2HOST_GAME_NAME " disc image";
    dialog.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_HIDEREADONLY | OFN_NOCHANGEDIR;
    return GetOpenFileNameA(&dialog) ? std::string(file) : std::string();
}
#endif

/* Started without arguments - from Explorer, a shortcut - the port plays its
   game from the player's own disc image: the one chosen before (kept in the
   PC settings, beside the executable), or asked for and checked to be the
   game's disc; the memory card a directory beside it too. In a window, with
   sound, on the GPU, with no time limit (the default is for test runs).
   An empty list: the player gave none. */
std::vector<std::string> PlayArguments(const char* self) {
#ifdef PS2HOST_GAME_EXECUTABLE
    wchar_t exe[MAX_PATH] = {};
    GetModuleFileNameW(nullptr, exe, MAX_PATH);
    const std::filesystem::path here = std::filesystem::path(exe).parent_path();
    ps2host::LoadSettings((here / "pc_settings.ini").string());     // where --memcard puts them
    std::string disc = ps2host::Setting("disc");
    // None chosen yet, or gone: an image of the game's disc beside the
    // executable is taken without asking.
    if (!IsGameDisc(disc)) {
        std::error_code error;
        for (const auto& entry : std::filesystem::directory_iterator(here, error)) {
            std::string ext = entry.path().extension().string();
            for (char& ch : ext) ch = char(tolower(static_cast<unsigned char>(ch)));
            if ((ext == ".iso" || ext == ".bin" || ext == ".cue") && IsGameDisc(entry.path().string())) {
                disc = entry.path().string();
                break;
            }
        }
    }
    // [ZeroLabs 2026-12-13] The player's disc in a drive ("E:"): ask for the
    // disc, not for an image. Cancel: the image picker below.
    while (ps2host::Disc::IsDrivePath(disc) && !IsGameDisc(disc)) {
        const std::string text = "Put the " PS2HOST_GAME_NAME " disc (" PS2HOST_GAME_EXECUTABLE ") in drive " +
                                 disc + ", then click Retry.\n\nCancel: choose a disc image instead.";
        if (MessageBoxA(nullptr, text.c_str(), PS2HOST_GAME_NAME, MB_RETRYCANCEL | MB_ICONINFORMATION) != IDRETRY) {
            disc.clear();
        }
    }
    while (!IsGameDisc(disc)) {
        if (!disc.empty() && GetFileAttributesA(disc.c_str()) != INVALID_FILE_ATTRIBUTES)
            MessageBoxA(nullptr, ("This is not an image of the " PS2HOST_GAME_NAME " disc "
                                  "(" PS2HOST_GAME_EXECUTABLE "):\n\n" + disc).c_str(),
                        PS2HOST_GAME_NAME, MB_OK | MB_ICONWARNING);
        disc = PickDisc();
        if (disc.empty()) return {};
    }
    if (disc != ps2host::Setting("disc")) ps2host::SetSetting("disc", disc);
    // No terminal to read: what the run says goes to a log beside it. Opened
    // once, shared (fopen's would lock the file to one stream), and given to
    // both: their lines in the order they were written.
    g_log = std::filesystem::path(exe).stem().string() + ".log";
    const std::string log = (here / g_log).string();
    std::FILE* stream = nullptr;
    freopen_s(&stream, "NUL", "w", stdout);    // streams with descriptors, in a windowed program
    freopen_s(&stream, "NUL", "w", stderr);
    const int file = _open(log.c_str(), _O_WRONLY | _O_CREAT | _O_TRUNC | _O_TEXT, _S_IREAD | _S_IWRITE);
    if (file >= 0) {
        _dup2(file, _fileno(stdout));
        _dup2(file, _fileno(stderr));
        _close(file);
    }
    std::setvbuf(stdout, nullptr, _IONBF, 0);  // a run ended by force loses nothing
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    std::fprintf(stderr, "[port] disc %s\n", disc.c_str());
    // The microprograms play reaches that have no compiled code, beside the
    // executable: the next build (port.py) compiles them.
    const std::string vu_missing = (here / "vu_programs_found.txt").string();
    // The flight recorder's last 60 s, written when the game closes (and into
    // each F12 capture): a bug's lead-up is there without a second run.
    const std::string flight_ring = (here / "flight_last.txt").string();
    // The save profile (a launcher's): its own memory card, "memcard_<name>"
    // beside the executable - beside "memcard" (the first profile's), so the
    // settings (read beside the card's folder) stay the same file for all.
    // No name, or one that is not a plain folder name: "memcard".
    std::string card = "memcard";
    const std::string profile = ps2host::Setting("save_profile");
    const bool plain = !profile.empty() && profile.size() <= 32 &&
                       profile.find_first_of("\\/:*?\"<>|.") == std::string::npos;
    if (plain) card += "_" + profile;
    std::fprintf(stderr, "[port] save profile %s (%s)\n", plain ? profile.c_str() : "Default", card.c_str());
    std::vector<std::string> arguments = {self, "--disc", disc, "--memcard", (here / card).string(), "--window", "--gpu",
                                          "--audio", "--timeout", "315360000",     // ten years
                                          "--vu-record-missing", vu_missing, "--flight-ring", flight_ring,
                                          "--hang-dump", (here / "hang.dmp").string()};
    // record_play (for testing): the session played in virtual time paced to
    // the clock - the same presses on the same frames give the same game -
    // its presses recorded, with the card and the settings as they were at
    // its start, into recordings/<date-time>/: any bug met is replayed
    // exactly, after the fact (--virtual-time --replay-input, from those
    // copies). The newest 10 are kept.
    // A player's session (not a scripted run): it keeps the GPU's pipeline
    // cache beside the settings, recorded or not (gpu_bridge.cpp).
    _putenv_s("PS2HOST_PLAYER_SESSION", "1");
    if (ps2host::SettingOn("record_play", true)) {
        namespace fs = std::filesystem;
        std::error_code error;
        const fs::path recordings = here / "recordings";
        char stamp[32] = "";
        const std::time_t now = std::time(nullptr);
        std::tm local{};
        localtime_s(&local, &now);
        std::strftime(stamp, sizeof stamp, "%Y%m%d-%H%M%S", &local);
        const fs::path session = recordings / stamp;
        fs::create_directories(session, error);
        fs::copy(here / card, session / "memcard", fs::copy_options::recursive, error);
        fs::copy_file(here / "pc_settings.ini", session / "pc_settings.ini", fs::copy_options::overwrite_existing, error);
        std::vector<fs::path> old;
        for (const auto& entry : fs::directory_iterator(recordings, error))
            if (entry.is_directory()) old.push_back(entry.path());
        std::sort(old.begin(), old.end());
        for (std::size_t i = 0; i + 10 < old.size(); ++i) fs::remove_all(old[i], error);
        // [ZeroLabs 2026-11-15] A recorded session plays EXACTLY as a session
        // not recorded: the same real-time clock, the same GS thread, the
        // same sound - no timing flag of its own. The recorder only writes:
        // the presses and the mouse by blank (input.txt), each blank's real
        // time (frames.log), the card and the settings at the start. So a
        // problem met while recording is a problem of the game, never of the
        // recorder. The price: a replay (--virtual-time --gs-step) follows
        // the same presses on the same blanks, but its pictures need not match
        // the session's frame for frame - real time decides where the game
        // drew. (Before: --virtual-time --paced --gs-step --iteration-ns 25,
        // exact replays, but a different game loop - the clock fell behind
        // in heavy places and the game and its sound played slower.)
        arguments.insert(arguments.end(), {"--record-input", (session / "input.txt").string()});
        if (!std::getenv("PS2HOST_FRAME_LOG"))
            _putenv_s("PS2HOST_FRAME_LOG", (session / "frames.log").string().c_str());
        if (std::FILE* note = std::fopen((session / "flags.txt").string().c_str(), "w")) {
            std::fprintf(note, "--virtual-time --gs-step \n");
            std::fclose(note);
        }
        if (std::FILE* note = std::fopen((session / "real_time.txt").string().c_str(), "w")) {
            std::fprintf(note, "Recorded in real time, as normal play. A replay follows the presses by blank; "
                               "its pictures are close to the session's, not exact.\n");
            std::fclose(note);
        }
        std::fprintf(stderr, "[port] recording this session (record_play, real time): %s\n", session.string().c_str());
    } else if (!std::getenv("PS2HOST_FRAME_LOG")) {
        // Not recorded: the frame log beside the executable all the same
        // (frames.log: each blank's real time, game pictures, GS busy), so a
        // player's session shows its own slow stretches - with the log's
        // "[audio] ran dry" lines, its own dropouts.
        _putenv_s("PS2HOST_FRAME_LOG", (here / "frames.log").string().c_str());
    }
    return arguments;
#else
    return {self};
#endif
}

}  // namespace

/* A port built as a windowed program has no console of its own. Started from
   a terminal its output goes to that one; redirected (a file, a pipe: the
   tools' runs), where it was sent. */
void AttachTerminal() {
    const HANDLE out = GetStdHandle(STD_OUTPUT_HANDLE);
    if (out != nullptr && out != INVALID_HANDLE_VALUE) return;
    if (!AttachConsole(ATTACH_PARENT_PROCESS)) return;
    std::FILE* stream = nullptr;
    freopen_s(&stream, "CONOUT$", "w", stdout);
    freopen_s(&stream, "CONOUT$", "w", stderr);
}

int main(int argc, char** argv) {
    AttachTerminal();
    std::vector<std::string> play;
    std::vector<char*> play_argv;
    if (argc == 1) {
        play = PlayArguments(argv[0]);
        if (play.empty()) return 0;
        for (std::string& arg : play) play_argv.push_back(arg.data());
        play_argv.push_back(nullptr);
        argc = int(play.size());
        argv = play_argv.data();
    }
    if (!HasAvx2()) {
        std::fprintf(stderr, "This build needs a processor with AVX2 (Intel Haswell, AMD Excavator or later).\n");
        return 70;
    }
#ifdef PS2HOST_GAME_TITLE
    ps2host::SetGameTitle(PS2HOST_GAME_TITLE);      // the window's (game.json's "title")
#endif
#ifdef PS2HOST_GAME_VERSION
    std::fprintf(stderr, "[port] %s, version %s\n", PS2HOST_GAME_TITLE, PS2HOST_GAME_VERSION);
#endif
    ps2host::RegisterFunctions(kGuestFunctions, kGuestFunctionCount);
    ps2host::RegisterOverlays(kGuestOverlays, kGuestOverlayCount);
    RegisterGameOverrides();
    const int code = ps2host::Main(argc, argv);
    if (!play.empty() && code != 0) {         // closing the window ends a run with 0
        std::fflush(nullptr);
        const std::string text = "The game stopped because of an error. What happened is in " +
                                 g_log + ", beside the game.";
        MessageBoxA(nullptr, text.c_str(), ps2host::GameTitle().empty() ? "PS2 port" : ps2host::GameTitle().c_str(),
                    MB_OK | MB_ICONERROR);
    }
    // What must be finished is (the report written, the settings and the
    // memory card saved as they changed, the WAV's header here); the rest -
    // the window, the GPU device, the threads - goes with the process.
    // Taken down one by one at exit, the Vulkan device's could hang
    // (vkDestroyDevice with the driver's threads and the renderer's images
    // still about), leaving a window that never closed.
    ps2host::CloseAudio();
    ps2host::ReleaseController();
    std::fflush(nullptr);
#ifdef PS2HOST_PGO_GENERATE
    __llvm_profile_write_file();            // (the profile's own writer runs at exit, which this skips)
#endif
    TerminateProcess(GetCurrentProcess(), UINT(code));
    return code;
}
