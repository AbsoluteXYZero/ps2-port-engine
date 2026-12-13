/*
 * The PC settings panel: F9 (or L3 + R3 on a controller) over any game.
 *
 * A port can put its PC settings in the game's own menus (Burnout 3's main
 * menu has PC SETTINGS); this panel is the engine's, for every port: the
 * settings the host itself applies, changed while the game runs and saved
 * with the PC settings (settings.h). While it is open the game is held
 * (PumpWindow) and gets no input.
 *
 * [ZeroLabs 2026-11-15] The keys that open it are settings (pc_menu_key,
 * pc_menu_pad); a game adds its own rows (AddPcMenuRows).
 *
 *   Up / Down          choose
 *   Left / Right       change (Enter or Cross too)
 *   F9, Esc, Circle    close
 */

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "ps2host/run.h"
#include "ps2host/settings.h"
#include "ps2host/texture_pack.h"

#ifdef _WIN32
#include <windows.h>
#endif

namespace ps2host {

namespace {

bool g_open = false;
bool g_releasing = false;                // closed, the game's input held back until the keys are let go
int g_row = 0;

struct Choice {
    const char* label;
    std::vector<std::string> values;        // as the setting keeps them
    std::vector<std::string> shown;         // as the panel says them
    std::string (*get)();
    void (*set)(const std::string&);
    const char* game_label;                 // short and in capitals, for a game's own menu (PcSettings)
    std::vector<std::string> game_values;
    const char* help;
};

std::string OnOff(bool on) { return on ? "on" : "off"; }

const std::vector<Choice>& Choices() {
    static const std::vector<Choice> choices = {
        // [ZeroLabs 2026-12-13] 5x: fills a 4K screen (2240 of its 2160 lines).
        {"Resolution", {"original", "2x", "3x", "4x", "5x", "display"},
         {"Original (640x448)", "2x", "3x", "4x", "5x", "The screen's"},
         [] { return Setting("resolution", "original"); },
         [](const std::string& v) { SetSetting("resolution", v); },
         "RESOLUTION", {"1X", "2X", "3X", "4X", "5X", "AUTO"}, "The resolution the game is drawn at."},
        {"Aspect ratio", {"4:3", "16:9", "auto"}, {"4:3", "16:9", "Fill the window"},
         [] { return Setting("aspect", "4:3"); },
         [](const std::string& v) { SetWindowAspect(v); },
         "ASPECT", {"4:3", "16:9", "FILL"}, "The picture's shape: 4:3, 16:9 or the window's."},
        {"Fullscreen", {"off", "on"}, {"Off", "On"},
         [] { return OnOff(WindowFullscreen()); },
         [](const std::string& v) { SetWindowFullscreen(v == "on"); },
         "FULLSCREEN", {"OFF", "ON"}, "Play in a window or on the whole screen."},
        {"V-sync", {"off", "on"}, {"Off", "On"},
         [] { return OnOff(WindowVsync()); },
         [](const std::string& v) { SetWindowVsync(v == "on"); },
         "V-SYNC", {"OFF", "ON"}, "Wait for the screen's refresh: no tearing."},
        {"Frame pacing", {"on", "off"}, {"On", "Off"},
         [] { return OnOff(SettingOn("frame_pacing", FramePacingDefault())); },
         [](const std::string& v) { SetSettingOn("frame_pacing", v == "on"); },
         "PACING", {"ON", "OFF"}, "Frame pacing: pictures shown at an even pace."},
        {"Texture pack", {"on", "off"}, {"On", "Off"},
         [] { return OnOff(texture_pack::Enabled()); },
         [](const std::string& v) {
             texture_pack::SetEnabled(v == "on");
             SetSettingOn("texture_pack", v == "on");
         },
         "TEXTURES", {"ON", "OFF"}, "The texture pack's textures, or the game's own."},
    };
    return choices;
}

// [ZeroLabs 2026-11-15] A game's own rows (AddPcMenuRows), numbered from
// kGameRow in Rows() so that the host's keep their numbers.
constexpr int kGameRow = 1000;

std::vector<PcMenuRow>& GameRows() {
    static std::vector<PcMenuRow> rows;
    return rows;
}

bool IsGameRow(int which) { return which >= kGameRow; }

// [ZeroLabs 2026-12-13] The host's rows a game does not offer
// (HidePcMenuRow), by label.
std::vector<std::string>& HiddenRows() {
    static std::vector<std::string> hidden;
    return hidden;
}

bool IsHidden(const char* label) {
    for (const std::string& hidden : HiddenRows())
        if (hidden == label) return true;
    return false;
}

// The rows shown: a texture pack's only when one is loaded, none the game
// hides; the game's; then Close.
std::vector<int> Rows() {
    std::vector<int> rows;
    const auto& c = Choices();
    for (int i = 0; i < int(c.size()); ++i) {
        if (IsHidden(c[i].label)) continue;
        if (std::string(c[i].label) != "Texture pack" || texture_pack::Count()) rows.push_back(i);
    }
    for (int i = 0; i < int(GameRows().size()); ++i) rows.push_back(kGameRow + i);
    rows.push_back(-1);
    return rows;
}

// [ZeroLabs 2026-11-15] A row's label and its value as the panel says it.
void RowText(int which, std::string* label, std::string* shown) {
    if (IsGameRow(which)) {
        const PcMenuRow& row = GameRows()[std::size_t(which - kGameRow)];
        const std::string now = Setting(row.key, row.fallback);
        *label = row.label;
        *shown = now;
        for (std::size_t i = 0; i < row.values.size(); ++i)
            if (row.values[i] == now) *shown = row.shown[i];
        return;
    }
    const Choice& c = Choices()[std::size_t(which)];
    const std::string now = c.get();
    *label = c.label;
    *shown = now;
    for (std::size_t i = 0; i < c.values.size(); ++i)
        if (c.values[i] == now) *shown = c.shown[i];
}

// [ZeroLabs 2026-11-15] The key that opens and closes the panel, as the
// panel's title names it (pc_menu_key).
// [ZeroLabs 2026-11-16] Any key: a Windows key code ("0x2D", as the
// launcher's key bindings are kept), or f8-f11 by name (the settings before
// it); 0 for "off" or none.
int ToggleKeyCode() {
    const std::string key = Setting("pc_menu_key", "f9");
    if (key == "off" || key.empty()) return 0;
    if (key.size() > 2 && key[0] == '0' && (key[1] == 'x' || key[1] == 'X'))
        return int(std::strtoul(key.c_str() + 2, nullptr, 16) & 0xFF);
#ifdef _WIN32
    if (key == "f8") return VK_F8;
    if (key == "f9") return VK_F9;
    if (key == "f10") return VK_F10;
    if (key == "f11") return VK_F11;
#endif
    return 0;
}

std::string ToggleKeyName() {
    const int vk = ToggleKeyCode();
    if (vk == 0) return "Esc";
#ifdef _WIN32
    // As Windows names it ("F9", "Insert"); keys on the extended part of the
    // keyboard need the flag for their own names.
    UINT scan = MapVirtualKeyW(UINT(vk), MAPVK_VK_TO_VSC);
    static const int kExtended[] = {VK_UP, VK_DOWN, VK_LEFT, VK_RIGHT, VK_INSERT, VK_DELETE, VK_HOME,
                                    VK_END, VK_PRIOR, VK_NEXT, VK_RCONTROL, VK_RMENU, VK_DIVIDE, VK_NUMLOCK};
    for (const int extended : kExtended)
        if (vk == extended) scan |= 0x100;
    wchar_t wide[64] = {};
    if (scan && GetKeyNameTextW(LONG(scan << 16), wide, 64) > 0) {
        char narrow[128] = {};
        WideCharToMultiByte(CP_UTF8, 0, wide, -1, narrow, sizeof narrow, nullptr, nullptr);
        return narrow;
    }
#endif
    char code[16];
    std::snprintf(code, sizeof code, "key 0x%02X", vk);
    return code;
}

void Draw(bool force = false) {
    std::vector<std::string> lines = {"PC SETTINGS   (" + ToggleKeyName() + " closes; the game waits)"};
    const std::vector<int> rows = Rows();
    // [ZeroLabs 2026-11-15] The value column past the longest label: no
    // label is cut.
    std::size_t column = 15;
    for (int which : rows) {
        if (which < 0) continue;
        std::string label, shown;
        RowText(which, &label, &shown);
        column = (std::max)(column, label.size());     // (windows.h's max macro)
    }
    for (int r = 0; r < int(rows.size()); ++r) {
        // [ZeroLabs 2026-11-15] A blank line above a group's first row
        // (PcMenuRow::gap_before). Only a line: the cursor skips it.
        if (IsGameRow(rows[r]) && GameRows()[std::size_t(rows[r] - kGameRow)].gap_before) lines.push_back("");
        std::string text;
        if (rows[r] < 0) {
            text = "Close";
        } else {
            std::string label, shown;
            RowText(rows[r], &label, &shown);
            text = label + std::string(column + 1 - label.size(), ' ') + "< " + shown + " >";
        }
        lines.push_back((r == g_row ? "> " : "  ") + text);
    }
    lines.push_back("");
    lines.push_back("Up/Down choose, Left/Right change");
    static std::vector<std::string> shown;
    if (force || lines != shown) SetWindowOverlay(lines);     // drawn again only when it changes
    shown = lines;
}

void Change(int step) {
    const std::vector<int> rows = Rows();
    const int which = rows[std::size_t(g_row)];
    if (which < 0) {
        g_open = false;
        SetWindowOverlay({});
        return;
    }
    // [ZeroLabs 2026-11-15] A game's row: its setting to the next value.
    if (IsGameRow(which)) {
        const PcMenuRow& row = GameRows()[std::size_t(which - kGameRow)];
        const std::string now = Setting(row.key, row.fallback);
        int at = 0;
        for (int i = 0; i < int(row.values.size()); ++i)
            if (row.values[std::size_t(i)] == now) at = i;
        const int count = int(row.values.size());
        if (count == 0) return;
        SetSetting(row.key, row.values[std::size_t(((at + step) % count + count) % count)]);
        return;
    }
    const Choice& c = Choices()[which];
    const std::string now = c.get();
    int at = 0;
    for (int i = 0; i < int(c.values.size()); ++i)
        if (c.values[i] == now) at = i;
    const int count = int(c.values.size());
    c.set(c.values[std::size_t(((at + step) % count + count) % count)]);
}

// Keys and buttons, each acting when it goes down.
enum Input { kToggle, kUp, kDown, kLeft, kRight, kAccept, kBack, kInputs };

std::array<bool, kInputs> Held() {
    std::array<bool, kInputs> held{};
    const bool focused = WindowFocused();
#ifdef _WIN32
    auto key = [&](int vk) { return focused && HostKeyDown(vk); };
    // [ZeroLabs 2026-11-15] The opening key from the settings (pc_menu_key).
    // [ZeroLabs 2026-11-16] Any key (ToggleKeyCode).
    const int toggle_vk = ToggleKeyCode();
    held[kToggle] = toggle_vk != 0 && key(toggle_vk);
    held[kUp] = key(VK_UP);
    held[kDown] = key(VK_DOWN);
    held[kLeft] = key(VK_LEFT);
    held[kRight] = key(VK_RIGHT);
    held[kAccept] = key(VK_RETURN);
    held[kBack] = key(VK_ESCAPE);
#endif
    HostPadState pad;
    if (focused && HostPad(&pad)) {
        // DualShock 2 order: 0 select, 1 L3, 2 R3, 3 start, 4 up, 5 right, 6 down, 7 left, 13 circle, 14 cross.
        auto button = [&](int bit) { return (pad.buttons >> bit) & 1; };
        // [ZeroLabs 2026-11-15] The opening buttons from the settings
        // (pc_menu_pad).
        const std::string combo = Setting("pc_menu_pad", "l3r3");
        bool toggle_pad = false;
        if (combo == "l3r3") toggle_pad = button(1) && button(2);
        if (combo == "select_start") toggle_pad = button(0) && button(3);
        if (combo == "select_l3") toggle_pad = button(0) && button(1);
        held[kToggle] = held[kToggle] || toggle_pad;
        held[kUp] = held[kUp] || button(4);
        held[kDown] = held[kDown] || button(6);
        held[kLeft] = held[kLeft] || button(7);
        held[kRight] = held[kRight] || button(5);
        held[kAccept] = held[kAccept] || button(14);
        held[kBack] = held[kBack] || button(13);
    }
    return held;
}

}  // namespace

std::vector<PcSetting> PcSettings() {
    std::vector<PcSetting> settings;
    for (int i : Rows()) {
        // [ZeroLabs 2026-11-15] A game's rows are the panel's only.
        if (i < 0 || IsGameRow(i)) continue;
        const Choice& c = Choices()[std::size_t(i)];
        const std::string now = c.get();
        std::string value = now;
        for (std::size_t v = 0; v < c.values.size(); ++v)
            if (c.values[v] == now) value = c.game_values[v];
        settings.push_back({c.game_label, value, c.help});
    }
    return settings;
}

void StepPcSetting(int index, int step) {
    int n = 0;
    for (int i : Rows()) {
        // [ZeroLabs 2026-11-15] A game's rows are the panel's only.
        if (i < 0 || IsGameRow(i)) continue;
        if (n++ != index) continue;
        const Choice& c = Choices()[std::size_t(i)];
        const std::string now = c.get();
        int at = 0;
        for (int v = 0; v < int(c.values.size()); ++v)
            if (c.values[std::size_t(v)] == now) at = v;
        const int count = int(c.values.size());
        c.set(c.values[std::size_t(((at + step) % count + count) % count)]);
        return;
    }
}

bool PcMenuOpen() { return g_open || g_releasing; }

void OpenPcMenu() {
    if (g_open) return;
    g_open = true;
    g_row = 0;
    Draw(true);
}

void UpdatePcMenu() {
    static std::array<bool, kInputs> before{};
    const std::array<bool, kInputs> now = Held();
    const bool was_open = g_open;
    auto went_down = [&](Input i) { return now[i] && !before[i]; };
    if (went_down(kToggle) || (g_open && went_down(kBack))) {
        g_open = !g_open;
        g_row = 0;
        if (!g_open) SetWindowOverlay({});
        else Draw(true);
    } else if (g_open) {
        const int rows = int(Rows().size());
        if (went_down(kUp)) g_row = (g_row + rows - 1) % rows;
        if (went_down(kDown)) g_row = (g_row + 1) % rows;
        if (went_down(kLeft)) Change(-1);
        if (went_down(kRight) || went_down(kAccept)) Change(+1);
    }
    before = now;
    if (!g_open && was_open) g_releasing = true;
    if (g_releasing) {
        bool any = false;
        for (bool held : now) any = any || held;
        g_releasing = any;
    }
    if (g_open) Draw();
}

// [ZeroLabs 2026-11-15] A game's own rows, after the host's.
void AddPcMenuRows(const std::vector<PcMenuRow>& rows) {
    for (const PcMenuRow& row : rows) GameRows().push_back(row);
}

// [ZeroLabs 2026-12-13] A host row the game does not offer: its setting stays
// at its value (pc_settings.ini still changes it).
void HidePcMenuRow(const std::string& label) { HiddenRows().push_back(label); }

}  // namespace ps2host
