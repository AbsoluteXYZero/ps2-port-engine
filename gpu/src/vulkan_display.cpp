/*
 * VulkanDisplay: an SDL3 window and a Vulkan swapchain presenting a picture.
 *
 * Each frame the picture goes into a host-visible staging buffer, is copied to
 * an image, and blitted - scaled, 4:3, letterboxed - onto the swapchain image,
 * which is cleared to black first. One frame is in flight: the fence is waited
 * before the staging buffer is written again. The swapchain presents in
 * MAILBOX mode where the driver has it (never blocking the emulation thread),
 * else IMMEDIATE, else FIFO, and is recreated when the window changes size.
 */

#include "ps2gpu/display.h"

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>
#include <volk.h>

#include "gpu_internal.h"
#include "AreaTex.h"             // gpu/third_party/smaa
#include "SearchTex.h"
#include "downsample_comp.h"
#include "fxaa_comp.h"
#include "crt_comp.h"
#include "deint_comp.h"
#include "smaa_blend_comp.h"
#include "smaa_edges_comp.h"
#include "smaa_weights_comp.h"

#include <algorithm>
#include <map>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace ps2gpu {

namespace {

class VulkanDisplay final : public Display {
public:
    ~VulkanDisplay() override;
    bool Init(const char* title, int width, int height);
    bool Present(const std::uint32_t* pixels, std::uint32_t width, std::uint32_t height) override;
    bool PresentImage(std::uint64_t image, int layout, std::uint32_t width, std::uint32_t height) override;
    bool PresentImageAt(std::uint64_t image, int layout, std::uint32_t width, std::uint32_t height,
                        std::uint64_t due_ns) override;
    bool PresentImageRowsAt(std::uint64_t image, int layout, std::uint32_t top, std::uint32_t width,
                            std::uint32_t height, std::uint64_t due_ns, int blend_top,
                            std::uint32_t line_rows) override;
    bool Pump() override;
    void SetFullscreen(bool on) override;
    bool Fullscreen() const override;
    void SetVsync(bool on) override;
    bool TakeCapture() override {
        const bool asked = capture_;
        capture_ = false;
        return asked;
    }
    bool capture_ = false;
    bool TakeTexturePackToggle() override {
        const bool asked = texture_pack_;
        texture_pack_ = false;
        return asked;
    }
    bool texture_pack_ = false;
    bool TakeFpsToggle() override {
        const bool asked = fps_toggle_;
        fps_toggle_ = false;
        return asked;
    }
    bool fps_toggle_ = false;
    double PresentsPerSecond() const override { return fps_.load(); }
    std::atomic<double> fps_{0.0};
    std::chrono::steady_clock::time_point fps_since_{};
    std::uint64_t fps_presents_ = 0;
    void SetAspect(float aspect) override { aspect_.store(aspect); }
    void SetAntiAliasing(AntiAliasing mode) override { anti_aliasing_.store(int(mode)); }
    void SetCrtFilter(CrtFilter mode) override { crt_filter_.store(int(mode)); }
    // [ZeroLabs 2026-12-14] SetPictureSaturation's.
    void SetPictureSaturation(float saturation) override { picture_saturation_.store(saturation); }
    // [ZeroLabs 2026-12-14] SetPictureFlash's.
    void SetPictureFlash(float amount, const float colour[3]) override {
        picture_flash_red_.store(colour[0]);
        picture_flash_green_.store(colour[1]);
        picture_flash_blue_.store(colour[2]);
        picture_flash_.store(amount);
    }
    void SetOverlay(std::vector<std::uint32_t> pixels, std::uint32_t width, std::uint32_t height) override {
        std::lock_guard<std::mutex> hold(overlay_lock_);
        overlay_ = std::move(pixels);
        overlay_width_ = width;
        overlay_height_ = height;
        ++overlay_generation_;
    }
    /* The overlay into the swapchain image (TRANSFER_DST) being made. */
    void DrawOverlay(VkImage target);
    std::mutex overlay_lock_;
    std::vector<std::uint32_t> overlay_;
    std::uint32_t overlay_width_ = 0, overlay_height_ = 0;
    std::uint64_t overlay_generation_ = 1;      // a SetOverlay's
    static constexpr VkDeviceSize kOverlayBytes = VkDeviceSize(1280) * 720 * 4;
    VkBuffer overlay_buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory overlay_memory_ = VK_NULL_HANDLE;
    void* overlay_mapped_ = nullptr;
    // The picture overlay (SetPictureOverlay): a game's element in the
    // picture's top right, its rows copied only where their alpha is not 0.
    void SetPictureOverlay(std::vector<std::uint32_t> pixels, std::uint32_t width, std::uint32_t height,
                           float margin) override {
        std::lock_guard<std::mutex> hold(picture_overlay_lock_);
        picture_overlay_ = std::move(pixels);
        picture_overlay_width_ = width;
        picture_overlay_height_ = height;
        picture_overlay_margin_ = margin;
        ++picture_overlay_generation_;
    }
    void PictureSize(std::uint32_t* width, std::uint32_t* height) const override {
        *width = picture_shown_width_.load();
        *height = picture_shown_height_.load();
    }
    /* The picture overlay into the swapchain image, the picture at
       (x0, y0) sized dw x dh there. */
    void DrawPictureOverlay(VkImage target, std::int32_t x0, std::int32_t y0, std::int32_t dw, std::int32_t dh);
    std::mutex picture_overlay_lock_;
    std::vector<std::uint32_t> picture_overlay_;
    std::uint32_t picture_overlay_width_ = 0, picture_overlay_height_ = 0;
    float picture_overlay_margin_ = 0.0f;
    std::uint64_t picture_overlay_generation_ = 1;
    static constexpr VkDeviceSize kPictureOverlayBytes = VkDeviceSize(1024) * 1024 * 4;
    VkBuffer picture_overlay_buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory picture_overlay_memory_ = VK_NULL_HANDLE;
    void* picture_overlay_mapped_ = nullptr;
    std::uint64_t picture_overlay_slot_generation_[8] = {};
    std::vector<VkBufferImageCopy> picture_overlay_spans_;
    std::atomic<std::uint32_t> picture_shown_width_{0}, picture_shown_height_{0};
    void SetTitle(const std::string& title) override {
        std::lock_guard<std::mutex> hold(title_lock_);
        title_ = title;
        title_changed_ = true;
    }
    std::mutex title_lock_;
    std::string title_;
    bool title_changed_ = false;
    float WindowAspect() const override {
        int w = 0, h = 0;
        if (!window_ || !SDL_GetWindowSizeInPixels(window_, &w, &h) || w <= 0 || h <= 0) return 0.0f;
        return float(w) / float(h);
    }
    std::atomic<float> aspect_{4.0f / 3.0f};
    std::uint32_t PixelHeight() const override {
        int w = 0, h = 0;
        if (!window_ || !SDL_GetWindowSizeInPixels(window_, &w, &h)) return 0;
        return std::uint32_t(h > 0 ? h : 0);
    }
    bool Vsync() const override { return vsync_; }
    Pacing TakePacing() override;
    bool Focused() const override;
    bool KeyDown(int scancode) const override;
    bool Pad(PadState* state) const override;
    std::string Describe() const override { return describe_; }
    Gpu* SharedGpu() override;
    const std::string& error() const { return error_; }

private:
    bool Check(VkResult result, const char* what);
    bool CreateSwapchain();
    void DestroySwapchain();
    bool EnsurePicture(std::uint32_t width, std::uint32_t height);
    void DestroyPicture();
    std::uint32_t FindMemory(std::uint32_t bits, VkMemoryPropertyFlags wanted) const;
    // PresentImageAt's: pictures copied and waiting, and the thread that
    // shows them when they are due.
    bool EnsurePaced(std::uint32_t width, std::uint32_t height);
    void DestroyPaced();
    void PresentLoop();

    SDL_Window* window_ = nullptr;
    // Every controller plugged in, in the order they were: opened and closed
    // by the window's thread (Pump), read from the EE's - under pads_lock_.
    struct Gamepad {
        SDL_Gamepad* pad = nullptr;
        std::uint32_t id = 0;
        std::uint32_t rumble = 0;           // as wanted: large << 16 | small
        std::uint32_t rumble_sent = 0;
        std::uint64_t rumble_renewed = 0;   // when SDL was last told (ms): its rumble lasts a while
        bool triggers_unsent = true;        // (plugged in since they were sent)
        TriggerEffect triggers_sent[2];
    };
    mutable std::mutex pads_lock_;
    std::vector<Gamepad> pads_;
    std::vector<std::uint32_t> trigger_targets_;        // SetTriggerTargets: none, every controller
    const Gamepad* FindPad(std::uint32_t id) const {
        for (const Gamepad& g : pads_)
            if (g.id == id) return &g;
        return nullptr;
    }
public:
    void SetRumble(std::uint16_t large, std::uint16_t small) override {
        std::lock_guard<std::mutex> hold(pads_lock_);
        for (Gamepad& g : pads_) g.rumble = std::uint32_t(large) << 16 | small;
    }
    void SetRumbleOf(std::uint32_t id, std::uint16_t large, std::uint16_t small) override {
        std::lock_guard<std::mutex> hold(pads_lock_);
        for (Gamepad& g : pads_)
            if (g.id == id) g.rumble = std::uint32_t(large) << 16 | small;
    }
    void SetTriggerEffects(TriggerEffect left, TriggerEffect right) override {
        std::lock_guard<std::mutex> hold(triggers_lock_);
        triggers_[0] = left;
        triggers_[1] = right;
    }
    void SetTriggerTargets(std::vector<std::uint32_t> ids) override {
        std::lock_guard<std::mutex> hold(triggers_lock_);
        trigger_targets_ = std::move(ids);
    }
    void SetPadMapping(const std::vector<std::string>& sources) override;
    std::vector<ControllerInfo> Controllers() const override;
    bool PadOf(std::uint32_t id, PadState* state) const override;
    void ReleaseController() override;
    std::mutex triggers_lock_;
    TriggerEffect triggers_[2];                         // left, right: wanted
    void SendTriggers(SDL_Gamepad* pad, const TriggerEffect& left, const TriggerEffect& right);
    bool TakeMouse(MouseState* state) override {
        std::lock_guard<std::mutex> hold(mouse_lock_);
        *state = mouse_;
        mouse_.pressed = 0;
        mouse_.wheel = 0.0f;
        mouse_.moved = false;
        mouse_.dx = mouse_.dy = 0.0f;
        return true;
    }
    void SetCursorArt(std::vector<std::uint32_t> rgba, std::uint32_t width, std::uint32_t height,
                      std::uint32_t hot_x, std::uint32_t hot_y) override {
        std::lock_guard<std::mutex> hold(mouse_lock_);
        cursor_art_ = std::move(rgba);
        cursor_width_ = width;
        cursor_height_ = height;
        cursor_hot_x_ = hot_x;
        cursor_hot_y_ = hot_y;
        cursor_size_ = 0;                   // made again at the window's size
    }
    void ShowGameCursor(bool on) override { cursor_wanted_.store(on); }
    void CaptureMouse(bool on) override { capture_wanted_.store(on); }
    // [ZeroLabs 2026-12-13] The gyros' turn since the last take (Pump adds
    // each sensor event's rate times its time step).
    bool TakeGyro(float* x, float* y, float* z) override {
        std::lock_guard<std::mutex> hold(gyro_lock_);
        *x = gyro_turn_[0];
        *y = gyro_turn_[1];
        *z = gyro_turn_[2];
        gyro_turn_[0] = gyro_turn_[1] = gyro_turn_[2] = 0.0f;
        return gyro_seen_;
    }
    void SaveRecentPictures(const std::string& dir) override;
    void SetFrameTag(std::uint64_t frame) override { frame_tag_.store(frame); }
    void SetPresentObserver(PresentObserver observer) override {
        std::lock_guard<std::mutex> hold(paced_lock_);
        observer_ = std::move(observer);
    }
private:
    PresentObserver observer_;              // SetPresentObserver (under paced_lock_)
    // The mouse (TakeMouse), from the window's events; the picture's place in
    // the window, in pixels, as the last present put it.
    std::mutex mouse_lock_;
    MouseState mouse_;
    // [ZeroLabs 2026-12-13] TakeGyro's: the turn added up (radians), each
    // controller's last sensor time (ns, SDL's) for the step.
    std::mutex gyro_lock_;
    float gyro_turn_[3] = {0.0f, 0.0f, 0.0f};
    bool gyro_seen_ = false;
    std::map<std::uint32_t, std::uint64_t> gyro_last_ns_;
    // CaptureMouse: wanted (any thread), and as set on the window (events').
    std::atomic<bool> capture_wanted_{false};
    bool capture_set_ = false;
    float mouse_px_ = 0.0f, mouse_py_ = 0.0f;   // the pointer, in the window's pixels
    std::atomic<std::int32_t> shown_x0_{0}, shown_y0_{0}, shown_w_{1}, shown_h_{1};
    void MouseAt(float x, float y);
    // The game's pointer: its art, and the cursor made from it at a size.
    std::vector<std::uint32_t> cursor_art_;
    std::uint32_t cursor_width_ = 0, cursor_height_ = 0, cursor_hot_x_ = 0, cursor_hot_y_ = 0;
    std::uint32_t cursor_size_ = 0;
    SDL_Cursor* cursor_ = nullptr;
    std::atomic<bool> cursor_wanted_{false};
    int cursor_showing_ = -1;               // what the window shows: -1 not yet set, 0 the system's, 1 the game's
    bool fullscreen_cursor_stale_ = false;
    void UpdateCursor();
    VkInstance instance_ = VK_NULL_HANDLE;
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkPhysicalDevice gpu_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    std::uint32_t family_ = 0;
    VkQueue queue_ = VK_NULL_HANDLE;
    // The window's presents on a queue of their own where the family has
    // two (else queue_): with vsync, the driver held the queue a present went
    // to until the screen took it, and the GS renderer's work queued behind
    // it - its 8 command buffers all in flight, the GS thread and the EE
    // waiting (a replay, real time: 4.0-10.5 s waiting for a free one; 0.2 s
    // with vsync off) and the sound running dry. Each present waits, on the
    // GPU, for everything handed to queue_ before it (handoffs_).
    VkQueue present_queue_ = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    VkFormat format_ = VK_FORMAT_UNDEFINED;
    VkExtent2D extent_{};
    std::vector<VkImage> images_;
    std::vector<VkSemaphore> rendered_;     // one per swapchain image
    VkSemaphore handoffs_[3] = {};          // queue_'s work so far, for a present (kInFlight)
    /* Before a submission to present_queue_: an empty submission to queue_
       that signals the slot's handoff semaphore, for it to wait on (none
       when the two are one queue). Holds g_queue_lock. */
    VkSemaphore Handoff();
    VkCommandPool pool_ = VK_NULL_HANDLE;
    // Presents in flight: each its command buffer, acquire semaphore and
    // fence, so a present waits for the one three before it, not the last
    // (with one, every present waited for all the GPU had been given - the
    // GS thread, which presents, in step with the GPU once a vertical blank).
    static constexpr int kInFlight = 3;
    VkCommandBuffer cmds_[kInFlight] = {};
    VkSemaphore acquireds_[kInFlight] = {};
    VkFence fences_[kInFlight] = {};
    /* Signalled as the acquired image is free (BeginPresent waits for it on
       the CPU): the present's submission never waits on the queue for the
       display - the queue the renderer shares, its work held behind each
       present's wait for a refresh (at 144 Hz the GS thread waited on its
       fences most of a loading screen, kept to 144 frames a second). */
    VkFence acquire_fences_[kInFlight] = {};
    /* A present begun and then left (PresentLoop: no picture due by then):
       its slot - the fence reset, the image acquired - is the next one's,
       taken up again by BeginPresent (HoldPresent). Left as it was, the
       fence was never signalled and the slot's next wait for it never ended
       (a game frozen on its first picture, the window maximized at once). */
    bool held_ = false;
    std::uint32_t held_index_ = 0;
    void HoldPresent(std::uint32_t index);
    void ReleaseHeld();
    /* The overlay's copy each slot's present reads (DrawOverlay): which of
       SetOverlay's panels it holds. One copy for all would be overwritten
       while an earlier present still read it - a panel changing twice a
       second (the FPS counter) would tear. */
    std::uint64_t overlay_slot_generation_[kInFlight] = {};
    int slot_ = 0;
    // The current present's (slot_'s).
    VkCommandBuffer cmd_ = VK_NULL_HANDLE;
    VkSemaphore acquired_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    VkPresentModeKHR mode_ = VK_PRESENT_MODE_FIFO_KHR;
    std::atomic<bool> vsync_{false};        // FIFO when set (SetVsync)

    VkBuffer staging_ = VK_NULL_HANDLE;
    VkDeviceMemory staging_memory_ = VK_NULL_HANDLE;
    void* mapped_ = nullptr;
    VkImage picture_ = VK_NULL_HANDLE;
    VkDeviceMemory picture_memory_ = VK_NULL_HANDLE;
    std::uint32_t picture_width_ = 0, picture_height_ = 0;

    // Set by Pump (the main thread), read where pictures are presented (the
    // GS thread, when it presents).
    std::atomic<bool> closed_{false}, stale_{false};
    /* Acquires the next swapchain image and begins the command buffer:
       false (with *ok) when there is nothing to present into. */
    bool BeginPresent(std::uint32_t* index, bool* ok);
    /* Clears the swapchain image, blits `source` (TRANSFER_SRC) to it 4:3,
       submits and presents. */
    bool FinishPresent(std::uint32_t index, VkImage source, std::uint32_t width, std::uint32_t height);
    /* Ends the command buffer, submits it and presents the image. */
    bool Submit(std::uint32_t index);
    bool dual_source_ = false;
    // ANTI-ALIASING (SetAntiAliasing): the picture copied into post_in_, and
    // smoothed by fxaa.comp into post_out_ (its size), or brought down to the
    // shown size by downsample.comp (supersampling's) - which goes to the
    // window instead.
    std::atomic<int> anti_aliasing_{int(AntiAliasing::kOff)};
    VkImage post_in_ = VK_NULL_HANDLE, post_out_ = VK_NULL_HANDLE;
    VkDeviceMemory post_in_memory_ = VK_NULL_HANDLE, post_out_memory_ = VK_NULL_HANDLE;
    VkImageView post_in_view_ = VK_NULL_HANDLE, post_out_view_ = VK_NULL_HANDLE;
    VkSampler post_sampler_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout post_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorPool post_descriptors_ = VK_NULL_HANDLE;
    VkDescriptorSet post_set_ = VK_NULL_HANDLE;
    VkPipelineLayout post_layout_ = VK_NULL_HANDLE;
    VkPipeline fxaa_pipeline_ = VK_NULL_HANDLE, downsample_pipeline_ = VK_NULL_HANDLE;
    std::uint32_t post_in_width_ = 0, post_in_height_ = 0, post_out_width_ = 0, post_out_height_ = 0;
    bool post_failed_ = false;              // the passes could not be made: pictures shown as drawn
    /* The pipelines (once) and the images at these sizes; false when there are none. */
    bool EnsurePost(std::uint32_t in_width, std::uint32_t in_height, std::uint32_t out_width,
                    std::uint32_t out_height);
    void DestroyPostImages();
    /* `source` (TRANSFER_SRC, width x height) through `pipeline` into post_out_ (left
       TRANSFER_SRC), in cmd_. */
    void RecordPost(VkImage source, std::uint32_t width, std::uint32_t height, VkPipeline pipeline);
    // CRT FILTER (SetCrtFilter): the picture after the anti-aliasing, copied
    // into crt_in_ and drawn by crt.comp into crt_out_ at the shown size -
    // then copied to the window 1:1. Images, set and pipeline of its own, so
    // it goes with any anti-aliasing.
    std::atomic<int> crt_filter_{int(CrtFilter::kOff)};
    std::atomic<float> picture_saturation_{1.0f};   // [ZeroLabs 2026-12-14] 1: the picture's own colour
    std::atomic<float> picture_flash_{0.0f};        // [ZeroLabs 2026-12-14] 0: no flash
    std::atomic<float> picture_flash_red_{1.0f}, picture_flash_green_{1.0f}, picture_flash_blue_{1.0f};
    VkImage crt_in_ = VK_NULL_HANDLE, crt_out_ = VK_NULL_HANDLE;
    VkDeviceMemory crt_in_memory_ = VK_NULL_HANDLE, crt_out_memory_ = VK_NULL_HANDLE;
    VkImageView crt_in_view_ = VK_NULL_HANDLE, crt_out_view_ = VK_NULL_HANDLE;
    VkSampler crt_sampler_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout crt_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorPool crt_descriptors_ = VK_NULL_HANDLE;
    VkDescriptorSet crt_set_ = VK_NULL_HANDLE;
    VkPipelineLayout crt_layout_ = VK_NULL_HANDLE;
    VkPipeline crt_pipeline_ = VK_NULL_HANDLE;
    std::uint32_t crt_in_width_ = 0, crt_in_height_ = 0, crt_out_width_ = 0, crt_out_height_ = 0;
    bool crt_failed_ = false;               // could not be made: pictures shown without it
    /* The pipeline (once) and the images at these sizes; false when there are none. */
    bool EnsureCrt(std::uint32_t in_width, std::uint32_t in_height, std::uint32_t out_width,
                   std::uint32_t out_height);
    void DestroyCrtImages();
    /* `source` (TRANSFER_SRC, width x height) through crt.comp into crt_out_
       (the shown size, left TRANSFER_SRC), in cmd_. */
    void RecordCrt(VkImage source, std::uint32_t width, std::uint32_t height, bool grille, bool beams = true,
                   float saturation = 1.0f, float flash = 0.0f, const float* flash_colour = nullptr);
    // Field mode (PresentImageRowsAt): the two fields woven into deint_.in,
    // drawn by deint.comp into deint_.out - each line of the field not shown
    // limited by the shown field's lines beside it - then copied into the
    // picture. Images, set and pipeline of its own.
    struct Deinterlace {
        VkImage in = VK_NULL_HANDLE, out = VK_NULL_HANDLE;
        VkDeviceMemory in_memory = VK_NULL_HANDLE, out_memory = VK_NULL_HANDLE;
        VkImageView in_view = VK_NULL_HANDLE, out_view = VK_NULL_HANDLE;
        VkSampler sampler = VK_NULL_HANDLE;
        VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
        VkDescriptorPool descriptors = VK_NULL_HANDLE;
        VkDescriptorSet set = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
        std::uint32_t width = 0, height = 0;
        bool failed = false;                // could not be made: the fields woven as they are
    } deint_;
    /* The pipeline (once) and the images at this size; false when there are none. */
    bool EnsureDeint(std::uint32_t width, std::uint32_t height);
    void DestroyDeintImages();
    // SMAA: post_in_ through its edges and blending weights (images of the
    // picture's size) into post_out_ - smaa_edges, smaa_weights and
    // smaa_blend.comp, each with a set of its own (three samplers, an
    // output image); its area and search tables uploaded once, from a
    // staging buffer kept until the end.
    enum { kSmaaEdges, kSmaaWeights, kSmaaArea, kSmaaSearch, kSmaaImages };
    VkImage smaa_image_[kSmaaImages] = {};
    VkDeviceMemory smaa_memory_[kSmaaImages] = {};
    VkImageView smaa_view_[kSmaaImages] = {};
    VkSampler smaa_point_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout smaa_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorPool smaa_descriptors_ = VK_NULL_HANDLE;
    VkDescriptorSet smaa_sets_[3] = {};
    VkPipelineLayout smaa_layout_ = VK_NULL_HANDLE;
    VkPipeline smaa_pipelines_[3] = {};
    VkBuffer smaa_staging_ = VK_NULL_HANDLE;
    VkDeviceMemory smaa_staging_memory_ = VK_NULL_HANDLE;
    bool smaa_tables_sent_ = false, smaa_failed_ = false;
    std::uint32_t smaa_width_ = 0, smaa_height_ = 0;
    VkImageView smaa_for_in_ = VK_NULL_HANDLE;      // post_in_'s view its sets were written with
    bool MakeSmaaImage(int which, VkFormat format, std::uint32_t width, std::uint32_t height, VkImageUsageFlags usage);
    /* The passes (once), their tables and images at this size; false when there are none. */
    bool EnsureSmaa(std::uint32_t width, std::uint32_t height);
    /* As RecordPost, through SMAA's three passes. */
    void RecordSmaa(VkImage source, std::uint32_t width, std::uint32_t height);
    void DestroySmaa();
    std::string describe_, error_;
    // PresentImageAt's pictures: copies of the frames' targets, three, each
    // its copy's command buffer and fence (the GS thread's own pool).
    static constexpr int kPaced = 3;
    struct PacedPicture {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkCommandBuffer copy = VK_NULL_HANDLE;
        VkFence copied = VK_NULL_HANDLE;
        std::uint32_t width = 0, height = 0;
        std::uint64_t due_ns = 0;
    };
    PacedPicture paced_[kPaced];
    // The last pictures shown, at 640x448 (a blit each, no wait): written out
    // with a capture (SaveRecentPictures) - a glitch as the player saw it,
    // timing untouched. PS2HOST_RECENT_PICTURES=0 turns it off.
    // PS2HOST_RECENT_PICTURES=<n>: n of them (up to kRecent; 120 by default) -
    // a whole cutscene's pictures, to measure its motion as shown.
    static constexpr int kRecent = 1200;
    int recent_slots_ = 120;
    static constexpr std::uint32_t kRecentWidth = 640, kRecentHeight = 448;
    VkImage recent_[kRecent] = {};
    VkDeviceMemory recent_memory_[kRecent] = {};
    std::uint64_t recent_frame_[kRecent] = {};
    char recent_path_[kRecent] = {};
    std::uint64_t recent_tag_[kRecent] = {};          // SetFrameTag's when recorded
    std::atomic<std::uint64_t> frame_tag_{0};                 // 'p' paced, 'f' FinishPresent
    std::uint32_t recent_size_[kRecent][2] = {};
    bool recent_made_ = false, recent_failed_ = false;
    int recent_next_ = 0, recent_count_ = 0;
    std::uint64_t recent_shown_ = 0;
    std::mutex recent_lock_;
    bool EnsureRecent();
    void RecordRecent(VkCommandBuffer cmd, VkImage source, std::uint32_t width, std::uint32_t height, char path);
    std::uint32_t paced_width_ = 0, paced_height_ = 0;
    VkCommandPool copy_pool_ = VK_NULL_HANDLE;
    std::mutex paced_lock_;                 // ready_, taken_, stop_
    std::condition_variable paced_wake_;
    std::deque<int> ready_;                 // pictures waiting to be shown, oldest first
    int taken_ = -1;                        // the one being shown
    // [ZeroLabs 2026-11-15] The one shown last (ShowAgain), -1 before any
    // and after a picture shown without pacing.
    int last_shown_ = -1;
    // [ZeroLabs 2026-11-15] ShowAgain's last: the overlay it showed, when.
    std::uint64_t reshown_overlay_ = 0;
    std::uint64_t reshown_ns_ = 0;
    // [ZeroLabs 2026-11-15] The last picture shown without pacing
    // (PresentImage: the renderer's own image, no copy kept), for ShowAgain:
    // 0 when the last one was not (a CPU picture, or a paced one).
    std::uint64_t direct_image_ = 0;
    int direct_layout_ = 0;
    std::uint32_t direct_width_ = 0, direct_height_ = 0;
    void ShowAgain() override;
    bool stop_ = false;
    std::thread present_thread_;
    std::mutex present_lock_;               // the swapchain and cmds_: the present thread, or Present
    // Present times (TakePacing): intervals since the last take.
    std::mutex pacing_lock_;
    std::chrono::steady_clock::time_point last_present_{};
    std::uint64_t presents_ = 0;
    double interval_sum_ = 0, interval_squares_ = 0, interval_longest_ = 0;
    std::unique_ptr<VulkanGpu> shared_;
};

Gpu* VulkanDisplay::SharedGpu() {
    if (!shared_) {
        auto gpu = std::make_unique<VulkanGpu>();
        std::string error;
        if (!gpu->InitShared(instance_, gpu_, device_, family_, queue_, dual_source_, describe_, &error))
            return nullptr;
        shared_ = std::move(gpu);
    }
    return shared_.get();
}

namespace {
/* A GPU's preference: PS2HOST_GPU=<part of its name> (any case: "intel",
   "4070") first - a laptop's integrated GPU measured beside its discrete
   one - then a discrete GPU. */
int DeviceScore(const VkPhysicalDeviceProperties& p) {
    int score = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 2 : 1;
    if (const char* want = std::getenv("PS2HOST_GPU")) {
        std::string name = p.deviceName, part = want;
        for (char& ch : name) ch = char(std::tolower(static_cast<unsigned char>(ch)));
        for (char& ch : part) ch = char(std::tolower(static_cast<unsigned char>(ch)));
        if (!part.empty() && name.find(part) != std::string::npos) score += 10;
    }
    return score;
}
}  // namespace

bool VulkanDisplay::Check(VkResult result, const char* what) {
    if (result == VK_SUCCESS) return true;
    char text[160];
    std::snprintf(text, sizeof text, "%s failed (VkResult %d)", what, int(result));
    error_ = text;
    return false;
}

bool VulkanDisplay::Init(const char* title, int width, int height) {
    if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_EVENTS)) {
        error_ = std::string("SDL_Init: ") + SDL_GetError();
        return false;
    }
    // Controllers: optional (the keyboard still plays), and read whichever
    // window has focus - the console's pad does not care either. With
    // PS2HOST_PAD_FOCUS=1, only while this window has it: two instances on
    // one PC each take the pad in turn.
    SDL_SetHint(SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, std::getenv("PS2HOST_PAD_FOCUS") ? "0" : "1");
    if (!SDL_InitSubSystem(SDL_INIT_GAMEPAD)) {
        std::fprintf(stderr, "[window] no game controllers: %s\n", SDL_GetError());
    } else {
        int joysticks = 0, gamepads = 0;
        // Wireless controllers can take a moment to be found.
        for (int waited = 0; waited < 1000 && joysticks == 0; waited += 50) {
            SDL_PumpEvents();
            SDL_free(SDL_GetJoysticks(&joysticks));
            if (joysticks == 0) SDL_Delay(50);
        }
        SDL_free(SDL_GetGamepads(&gamepads));
        std::fprintf(stderr, "[window] %d controller(s) plugged in, %d of them with a known layout\n", joysticks,
                     gamepads);
    }
    if (!Check(volkInitialize(), "volkInitialize (is there a Vulkan driver?)")) return false;
    // PS2HOST_WINDOW_START, for test runs on a machine someone is using:
    // "minimized" - on the taskbar, never taking the focus (nothing is
    // presented while minimized: not for timing the present path);
    // "background" - shown without taking the focus, so presents and vsync
    // run as in play (for timing runs).
    SDL_WindowFlags flags = SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE;
    const char* start = std::getenv("PS2HOST_WINDOW_START");
    const std::string start_mode = start ? start : "";
    if (start_mode == "minimized" || start_mode == "background")
        SDL_SetHint(SDL_HINT_WINDOW_ACTIVATE_WHEN_SHOWN, "0");
    if (start_mode == "minimized") flags |= SDL_WINDOW_MINIMIZED;
    window_ = SDL_CreateWindow(title, width, height, flags);
    if (!window_) {
        error_ = std::string("SDL_CreateWindow: ") + SDL_GetError();
        return false;
    }
    // Not taking the focus still opens a window on top of the others: put it
    // under them (background), or make sure it is minimized.
    if (start_mode == "minimized" || start_mode == "background") {
        HWND hwnd = static_cast<HWND>(SDL_GetPointerProperty(SDL_GetWindowProperties(window_),
                                                             SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr));
        if (hwnd && start_mode == "background")
            SetWindowPos(hwnd, HWND_BOTTOM, 0, 0, 0, 0, SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOSIZE);
        if (hwnd && start_mode == "minimized" && !IsIconic(hwnd)) ShowWindow(hwnd, SW_SHOWMINNOACTIVE);
    }

    // The instance, with the extensions SDL needs for its surface.
    Uint32 count = 0;
    const char* const* extensions = SDL_Vulkan_GetInstanceExtensions(&count);
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = title;
    app.apiVersion = VK_API_VERSION_1_3;      // the GS renderer draws on this device too
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = count;
    ici.ppEnabledExtensionNames = extensions;
    if (!Check(vkCreateInstance(&ici, nullptr, &instance_), "vkCreateInstance")) return false;
    volkLoadInstance(instance_);
    if (!SDL_Vulkan_CreateSurface(window_, instance_, nullptr, &surface_)) {
        error_ = std::string("SDL_Vulkan_CreateSurface: ") + SDL_GetError();
        return false;
    }

    // A GPU with a queue that draws and presents; a discrete one first.
    std::uint32_t gpus = 0;
    vkEnumeratePhysicalDevices(instance_, &gpus, nullptr);
    std::vector<VkPhysicalDevice> list(gpus);
    vkEnumeratePhysicalDevices(instance_, &gpus, list.data());
    int best = -1;
    for (VkPhysicalDevice candidate : list) {
        std::uint32_t families = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(candidate, &families, nullptr);
        std::vector<VkQueueFamilyProperties> props(families);
        vkGetPhysicalDeviceQueueFamilyProperties(candidate, &families, props.data());
        for (std::uint32_t f = 0; f < families; ++f) {
            VkBool32 present = VK_FALSE;
            vkGetPhysicalDeviceSurfaceSupportKHR(candidate, f, surface_, &present);
            if (!(props[f].queueFlags & VK_QUEUE_GRAPHICS_BIT) || !present) continue;
            VkPhysicalDeviceProperties p;
            vkGetPhysicalDeviceProperties(candidate, &p);
            const int score = DeviceScore(p);
            if (score > best) {
                best = score;
                gpu_ = candidate;
                family_ = f;
            }
            break;
        }
    }
    if (!gpu_) {
        error_ = "no Vulkan device can draw and present to the window";
        return false;
    }
    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(gpu_, &p);
    char text[320];
    std::snprintf(text, sizeof text, "%s (Vulkan %u.%u.%u, driver %u)", p.deviceName,
                  VK_API_VERSION_MAJOR(p.apiVersion), VK_API_VERSION_MINOR(p.apiVersion),
                  VK_API_VERSION_PATCH(p.apiVersion), p.driverVersion);
    describe_ = text;

    // Two queues where the family has them: the GS renderer's (and the
    // pictures copied for the window), and the presents' (present_queue_).
    std::uint32_t family_queues = 1;
    {
        std::uint32_t count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(gpu_, &count, nullptr);
        std::vector<VkQueueFamilyProperties> props(count);
        vkGetPhysicalDeviceQueueFamilyProperties(gpu_, &count, props.data());
        if (family_ < count) family_queues = std::min(props[family_].queueCount, 2u);
    }
    const float priorities[2] = {1.0f, 1.0f};
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = family_;
    qci.queueCount = family_queues;
    qci.pQueuePriorities = priorities;
    const char* device_extensions[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    // What the GS renderer needs, for when it draws on this device
    // (SharedGpu): dynamic rendering, and dual-source blending if there is any.
    VkPhysicalDeviceFeatures supported;
    vkGetPhysicalDeviceFeatures(gpu_, &supported);
    dual_source_ = supported.dualSrcBlend == VK_TRUE;
    VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    v13.dynamicRendering = VK_TRUE;
    v13.synchronization2 = VK_TRUE;
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    features.features.dualSrcBlend = supported.dualSrcBlend;
    features.features.logicOp = supported.logicOp;
    features.features.textureCompressionBC = supported.textureCompressionBC;     // texture packs' DDS
    features.features.samplerAnisotropy = supported.samplerAnisotropy;           // ...filtered at a slant
    features.pNext = &v13;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &features;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 1;
    dci.ppEnabledExtensionNames = device_extensions;
    if (!Check(vkCreateDevice(gpu_, &dci, nullptr, &device_), "vkCreateDevice")) return false;
    // Device functions stay the loader's: see gpu.cpp.
    vkGetDeviceQueue(device_, family_, 0, &queue_);
    present_queue_ = queue_;
    if (family_queues > 1) vkGetDeviceQueue(device_, family_, 1, &present_queue_);

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = family_;
    if (!Check(vkCreateCommandPool(device_, &pci, nullptr, &pool_), "vkCreateCommandPool")) return false;
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = pool_;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = kInFlight;
    if (!Check(vkAllocateCommandBuffers(device_, &cai, cmds_), "vkAllocateCommandBuffers")) return false;
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    for (int i = 0; i < kInFlight; ++i) {
        if (!Check(vkCreateSemaphore(device_, &sci, nullptr, &acquireds_[i]), "vkCreateSemaphore")) return false;
        if (!Check(vkCreateSemaphore(device_, &sci, nullptr, &handoffs_[i]), "vkCreateSemaphore")) return false;
        if (!Check(vkCreateFence(device_, &fci, nullptr, &fences_[i]), "vkCreateFence")) return false;
        VkFenceCreateInfo unsignalled{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        if (!Check(vkCreateFence(device_, &unsignalled, nullptr, &acquire_fences_[i]), "vkCreateFence")) return false;
    }
    cmd_ = cmds_[0];
    acquired_ = acquireds_[0];
    fence_ = fences_[0];
    return CreateSwapchain();
}

bool VulkanDisplay::CreateSwapchain() {
    VkSurfaceCapabilitiesKHR caps;
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(gpu_, surface_, &caps);
    int w = 0, h = 0;
    SDL_GetWindowSizeInPixels(window_, &w, &h);
    extent_ = caps.currentExtent.width != 0xFFFFFFFFu ? caps.currentExtent
              : VkExtent2D{std::uint32_t(w), std::uint32_t(h)};
    if (extent_.width == 0 || extent_.height == 0) return true;      // minimised: nothing to show
    if (!(caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT)) {
        error_ = "the swapchain cannot be a transfer destination";
        return false;
    }

    std::uint32_t n = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(gpu_, surface_, &n, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(n);
    vkGetPhysicalDeviceSurfaceFormatsKHR(gpu_, surface_, &n, formats.data());
    VkSurfaceFormatKHR chosen = formats.empty() ? VkSurfaceFormatKHR{} : formats[0];
    for (const auto& f : formats)
        if (f.format == VK_FORMAT_B8G8R8A8_UNORM) chosen = f;
    format_ = chosen.format;

    vkGetPhysicalDeviceSurfacePresentModesKHR(gpu_, surface_, &n, nullptr);
    std::vector<VkPresentModeKHR> modes(n);
    vkGetPhysicalDeviceSurfacePresentModesKHR(gpu_, surface_, &n, modes.data());
    mode_ = VK_PRESENT_MODE_FIFO_KHR;            // every device has it
    if (!vsync_)
        for (VkPresentModeKHR m : {VK_PRESENT_MODE_IMMEDIATE_KHR, VK_PRESENT_MODE_MAILBOX_KHR})
            if (std::find(modes.begin(), modes.end(), m) != modes.end()) mode_ = m;
    // [ZeroLabs 2026-11-15] V-sync on: MAILBOX where the driver has it -
    // shown at the refresh, no tearing, and a present never waits. Under
    // FIFO, once the swapchain's queue was full (the PC settings panel's
    // redraws, a fullscreen change) a game making exactly 60 a second never
    // drained it: each present waited for a refresh inside the driver,
    // holding NVIDIA's device lock, and the renderer's worker waited on that
    // lock (70% of its time) - the GS thread 100% held back, 14-36
    // pictures a second. (A lock of the present queue's own did not help:
    // the lock is the driver's.) Same gameplay, no panel, 900 pictures:
    // intervals 99% 16.80 ms, longest 17.61 (FIFO 17.08, 17.97), 0 late.
    // FIFO stays where there is no MAILBOX.
    if (vsync_ && std::find(modes.begin(), modes.end(), VK_PRESENT_MODE_MAILBOX_KHR) != modes.end())
        mode_ = VK_PRESENT_MODE_MAILBOX_KHR;

    VkSwapchainCreateInfoKHR sci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    sci.surface = surface_;
    sci.minImageCount = std::max(caps.minImageCount, 2u);
    if (caps.maxImageCount) sci.minImageCount = std::min(sci.minImageCount + 1, caps.maxImageCount);
    sci.imageFormat = format_;
    sci.imageColorSpace = chosen.colorSpace;
    sci.imageExtent = extent_;
    sci.imageArrayLayers = 1;
    sci.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    sci.preTransform = caps.currentTransform;
    sci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sci.presentMode = mode_;
    sci.clipped = VK_TRUE;
    sci.oldSwapchain = swapchain_;
    VkSwapchainKHR created = VK_NULL_HANDLE;
    if (!Check(vkCreateSwapchainKHR(device_, &sci, nullptr, &created), "vkCreateSwapchainKHR")) return false;
    DestroySwapchain();
    swapchain_ = created;
    vkGetSwapchainImagesKHR(device_, swapchain_, &n, nullptr);
    images_.resize(n);
    vkGetSwapchainImagesKHR(device_, swapchain_, &n, images_.data());
    VkSemaphoreCreateInfo semaphore{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    rendered_.resize(n);
    for (auto& s : rendered_)
        if (!Check(vkCreateSemaphore(device_, &semaphore, nullptr, &s), "vkCreateSemaphore")) return false;
    stale_ = false;
    return true;
}

void VulkanDisplay::DestroySwapchain() {
    if (!device_) return;
    {
        std::lock_guard<std::mutex> hold(g_queue_lock);
        vkDeviceWaitIdle(device_);
    }
    for (VkSemaphore s : rendered_) vkDestroySemaphore(device_, s, nullptr);
    rendered_.clear();
    images_.clear();
    if (swapchain_) vkDestroySwapchainKHR(device_, swapchain_, nullptr);
    swapchain_ = VK_NULL_HANDLE;
}

std::uint32_t VulkanDisplay::FindMemory(std::uint32_t bits, VkMemoryPropertyFlags wanted) const {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(gpu_, &mp);
    for (std::uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & wanted) == wanted) return i;
    return ~0u;
}

void VulkanDisplay::DestroyPicture() {
    if (!device_) return;
    if (mapped_) vkUnmapMemory(device_, staging_memory_);
    mapped_ = nullptr;
    if (staging_) vkDestroyBuffer(device_, staging_, nullptr);
    if (staging_memory_) vkFreeMemory(device_, staging_memory_, nullptr);
    if (picture_) vkDestroyImage(device_, picture_, nullptr);
    if (picture_memory_) vkFreeMemory(device_, picture_memory_, nullptr);
    staging_ = VK_NULL_HANDLE;
    staging_memory_ = picture_memory_ = VK_NULL_HANDLE;
    picture_ = VK_NULL_HANDLE;
    picture_width_ = picture_height_ = 0;
}

bool VulkanDisplay::EnsurePicture(std::uint32_t width, std::uint32_t height) {
    if (width == picture_width_ && height == picture_height_ && picture_) return true;
    {
        std::lock_guard<std::mutex> hold(g_queue_lock);
        vkDeviceWaitIdle(device_);
    }
    DestroyPicture();
    const VkDeviceSize bytes = VkDeviceSize(width) * height * 4;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = bytes;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    if (!Check(vkCreateBuffer(device_, &bci, nullptr, &staging_), "vkCreateBuffer")) return false;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device_, staging_, &req);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = FindMemory(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!Check(vkAllocateMemory(device_, &mai, nullptr, &staging_memory_), "vkAllocateMemory (staging)"))
        return false;
    vkBindBufferMemory(device_, staging_, staging_memory_, 0);
    vkMapMemory(device_, staging_memory_, 0, bytes, 0, &mapped_);

    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_B8G8R8A8_UNORM;
    ici.extent = {width, height, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (!Check(vkCreateImage(device_, &ici, nullptr, &picture_), "vkCreateImage")) return false;
    vkGetImageMemoryRequirements(device_, picture_, &req);
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = FindMemory(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!Check(vkAllocateMemory(device_, &mai, nullptr, &picture_memory_), "vkAllocateMemory (picture)"))
        return false;
    vkBindImageMemory(device_, picture_, picture_memory_, 0);
    picture_width_ = width;
    picture_height_ = height;
    return true;
}

void Barrier(VkCommandBuffer cmd, VkImage image, VkImageLayout from, VkImageLayout to,
             VkAccessFlags src, VkAccessFlags dst, VkPipelineStageFlags src_stage,
             VkPipelineStageFlags dst_stage) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout = from;
    b.newLayout = to;
    b.srcAccessMask = src;
    b.dstAccessMask = dst;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &b);
}

bool VulkanDisplay::BeginPresent(std::uint32_t* index, bool* ok) {
    *ok = true;
    if (closed_) {
        *ok = false;
        return false;
    }
    if (held_) {
        held_ = false;
        if (!stale_) {
            // The slot and image a left present took: begun again.
            *index = held_index_;
            vkResetCommandBuffer(cmd_, 0);
            VkCommandBufferBeginInfo again{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            again.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkBeginCommandBuffer(cmd_, &again);
            return true;
        }
        ReleaseHeld();
    }
    if (stale_ && !CreateSwapchain()) {
        *ok = false;
        return false;
    }
    if (!swapchain_ || extent_.width == 0 || extent_.height == 0) return false;
    slot_ = (slot_ + 1) % kInFlight;
    cmd_ = cmds_[slot_];
    acquired_ = acquireds_[slot_];
    fence_ = fences_[slot_];
    vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX);
    VkFence acquire_fence = acquire_fences_[slot_];
    vkResetFences(device_, 1, &acquire_fence);
    VkResult r = vkAcquireNextImageKHR(device_, swapchain_, UINT64_MAX, acquired_, acquire_fence, index);
    if (r == VK_ERROR_OUT_OF_DATE_KHR) {
        stale_ = true;
        return false;
    }
    if (r != VK_SUBOPTIMAL_KHR && !Check(r, "vkAcquireNextImageKHR")) {
        *ok = false;
        return false;
    }
    vkWaitForFences(device_, 1, &acquire_fence, VK_TRUE, UINT64_MAX);
    vkResetFences(device_, 1, &fence_);
    vkResetCommandBuffer(cmd_, 0);
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd_, &begin);
    return true;
}

void VulkanDisplay::HoldPresent(std::uint32_t index) {
    vkEndCommandBuffer(cmd_);
    held_ = true;
    held_index_ = index;
}

// A held present whose swapchain is to be remade: its acquire's semaphore
// waited on and its fence signalled by an empty submission, so neither is
// left behind (the image goes with the old swapchain).
void VulkanDisplay::ReleaseHeld() {
    const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.waitSemaphoreCount = 1;
    submit.pWaitSemaphores = &acquired_;
    submit.pWaitDstStageMask = &wait_stage;
    std::lock_guard<std::mutex> hold(g_queue_lock);
    Check(vkQueueSubmit(present_queue_, 1, &submit, fence_), "vkQueueSubmit (a held present let go)");
}

VkSemaphore VulkanDisplay::Handoff() {
    if (present_queue_ == queue_) return VK_NULL_HANDLE;
    VkSemaphore handoff = handoffs_[slot_];
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.signalSemaphoreCount = 1;
    submit.pSignalSemaphores = &handoff;
    if (!Check(vkQueueSubmit(queue_, 1, &submit, VK_NULL_HANDLE), "vkQueueSubmit (a present's handoff)"))
        return VK_NULL_HANDLE;
    return handoff;
}

void VulkanDisplay::DrawOverlay(VkImage target) {
    std::lock_guard<std::mutex> hold(overlay_lock_);
    if (overlay_.empty() || !overlay_width_ || !overlay_height_) return;
    if (!overlay_buffer_) {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = kOverlayBytes * kInFlight;
        bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        if (vkCreateBuffer(device_, &bci, nullptr, &overlay_buffer_) != VK_SUCCESS) return;
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(device_, overlay_buffer_, &req);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = FindMemory(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (vkAllocateMemory(device_, &mai, nullptr, &overlay_memory_) != VK_SUCCESS) return;
        vkBindBufferMemory(device_, overlay_buffer_, overlay_memory_, 0);
        vkMapMemory(device_, overlay_memory_, 0, kOverlayBytes * kInFlight, 0, &overlay_mapped_);
    }
    const std::uint32_t w = std::min(overlay_width_, extent_.width > 16 ? extent_.width - 16 : 0u);
    const std::uint32_t h = std::min(overlay_height_, extent_.height > 16 ? extent_.height - 16 : 0u);
    if (!w || !h || VkDeviceSize(overlay_width_) * overlay_height_ * 4 > kOverlayBytes) return;
    // This slot's copy (BeginPresent waited for its fence: no present reads it).
    const VkDeviceSize offset = kOverlayBytes * VkDeviceSize(slot_);
    if (overlay_slot_generation_[slot_] != overlay_generation_) {
        std::memcpy(static_cast<char*>(overlay_mapped_) + offset, overlay_.data(),
                    std::size_t(overlay_width_) * overlay_height_ * 4);
        overlay_slot_generation_[slot_] = overlay_generation_;
    }
    VkBufferImageCopy copy{};
    copy.bufferOffset = offset;
    copy.bufferRowLength = overlay_width_;
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageOffset = {16, 16, 0};
    copy.imageExtent = {w, h, 1};
    vkCmdCopyBufferToImage(cmd_, overlay_buffer_, target, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
}

void VulkanDisplay::DrawPictureOverlay(VkImage target, std::int32_t x0, std::int32_t y0, std::int32_t dw,
                                       std::int32_t dh) {
    picture_shown_width_ = std::uint32_t(std::max(dw, 0));
    picture_shown_height_ = std::uint32_t(std::max(dh, 0));
    std::lock_guard<std::mutex> hold(picture_overlay_lock_);
    const std::uint32_t w = picture_overlay_width_, h = picture_overlay_height_;
    if (picture_overlay_.empty() || !w || !h || VkDeviceSize(w) * h * 4 > kPictureOverlayBytes) return;
    if (!picture_overlay_buffer_) {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = kPictureOverlayBytes * kInFlight;
        bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        if (vkCreateBuffer(device_, &bci, nullptr, &picture_overlay_buffer_) != VK_SUCCESS) return;
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(device_, picture_overlay_buffer_, &req);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = FindMemory(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (vkAllocateMemory(device_, &mai, nullptr, &picture_overlay_memory_) != VK_SUCCESS) return;
        vkBindBufferMemory(device_, picture_overlay_buffer_, picture_overlay_memory_, 0);
        vkMapMemory(device_, picture_overlay_memory_, 0, kPictureOverlayBytes * kInFlight, 0, &picture_overlay_mapped_);
    }
    // In the picture's top right, `margin` of its height in from the edges;
    // the window's pixels (the parts past the window's edge left out).
    const std::int32_t inset = std::int32_t(float(dh) * picture_overlay_margin_);
    const std::int32_t left = x0 + dw - inset - std::int32_t(w);
    const std::int32_t top = y0 + inset;
    if (left < 0 || top < 0 || left + std::int32_t(w) > std::int32_t(extent_.width) ||
        top + std::int32_t(h) > std::int32_t(extent_.height))
        return;
    // This slot's copy (BeginPresent waited for its fence: no present reads it).
    const VkDeviceSize offset = kPictureOverlayBytes * VkDeviceSize(slot_);
    if (picture_overlay_slot_generation_[slot_] != picture_overlay_generation_) {
        std::memcpy(static_cast<char*>(picture_overlay_mapped_) + offset, picture_overlay_.data(),
                    std::size_t(w) * h * 4);
        picture_overlay_slot_generation_[slot_] = picture_overlay_generation_;
    }
    // A copy for each row's run of opaque pixels (alpha not 0).
    picture_overlay_spans_.clear();
    for (std::uint32_t y = 0; y < h; ++y) {
        const std::uint32_t* row = picture_overlay_.data() + std::size_t(y) * w;
        std::uint32_t x = 0;
        while (x < w) {
            while (x < w && (row[x] >> 24) == 0) ++x;
            const std::uint32_t start = x;
            while (x < w && (row[x] >> 24) != 0) ++x;
            if (x == start) continue;
            VkBufferImageCopy copy{};
            copy.bufferOffset = offset + (VkDeviceSize(y) * w + start) * 4;
            copy.bufferRowLength = w;
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageOffset = {left + std::int32_t(start), top + std::int32_t(y), 0};
            copy.imageExtent = {x - start, 1, 1};
            picture_overlay_spans_.push_back(copy);
        }
    }
    if (picture_overlay_spans_.empty()) return;
    vkCmdCopyBufferToImage(cmd_, picture_overlay_buffer_, target, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           std::uint32_t(picture_overlay_spans_.size()), picture_overlay_spans_.data());
}

void VulkanDisplay::DestroyPostImages() {
    if (!device_) return;
    if (post_in_view_) vkDestroyImageView(device_, post_in_view_, nullptr);
    if (post_out_view_) vkDestroyImageView(device_, post_out_view_, nullptr);
    if (post_in_) vkDestroyImage(device_, post_in_, nullptr);
    if (post_out_) vkDestroyImage(device_, post_out_, nullptr);
    if (post_in_memory_) vkFreeMemory(device_, post_in_memory_, nullptr);
    if (post_out_memory_) vkFreeMemory(device_, post_out_memory_, nullptr);
    post_in_view_ = post_out_view_ = VK_NULL_HANDLE;
    post_in_ = post_out_ = VK_NULL_HANDLE;
    post_in_memory_ = post_out_memory_ = VK_NULL_HANDLE;
    post_in_width_ = post_in_height_ = post_out_width_ = post_out_height_ = 0;
}

bool VulkanDisplay::EnsurePost(std::uint32_t width, std::uint32_t height, std::uint32_t out_width,
                               std::uint32_t out_height) {
    if (post_failed_) return false;
    if (width == post_in_width_ && height == post_in_height_ && out_width == post_out_width_ &&
        out_height == post_out_height_ && post_out_)
        return true;
    post_failed_ = true;                    // until it is all made
    if (!fxaa_pipeline_) {
        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (!Check(vkCreateSampler(device_, &sci, nullptr, &post_sampler_), "vkCreateSampler (FXAA)")) return false;
        VkDescriptorSetLayoutBinding bindings[2] = {};
        bindings[0].binding = 0;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[0].descriptorCount = 1;
        bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bindings[1].binding = 1;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        bindings[1].descriptorCount = 1;
        bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorSetLayoutCreateInfo lci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        lci.bindingCount = 2;
        lci.pBindings = bindings;
        if (!Check(vkCreateDescriptorSetLayout(device_, &lci, nullptr, &post_set_layout_), "FXAA set layout"))
            return false;
        const VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
                                               {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1}};
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpi.maxSets = 1;
        dpi.poolSizeCount = 2;
        dpi.pPoolSizes = sizes;
        if (!Check(vkCreateDescriptorPool(device_, &dpi, nullptr, &post_descriptors_), "FXAA descriptor pool"))
            return false;
        VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dai.descriptorPool = post_descriptors_;
        dai.descriptorSetCount = 1;
        dai.pSetLayouts = &post_set_layout_;
        if (!Check(vkAllocateDescriptorSets(device_, &dai, &post_set_), "FXAA descriptor set")) return false;
        const VkPushConstantRange size{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &post_set_layout_;
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &size;
        if (!Check(vkCreatePipelineLayout(device_, &pli, nullptr, &post_layout_), "FXAA pipeline layout"))
            return false;
        const struct { const std::uint32_t* code; std::size_t bytes; VkPipeline* pipeline; } shaders[2] = {
            {spirv_fxaa_comp, sizeof spirv_fxaa_comp, &fxaa_pipeline_},
            {spirv_downsample_comp, sizeof spirv_downsample_comp, &downsample_pipeline_},
        };
        for (const auto& shader : shaders) {
            VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            smi.codeSize = shader.bytes;
            smi.pCode = shader.code;
            VkShaderModule module = VK_NULL_HANDLE;
            if (!Check(vkCreateShaderModule(device_, &smi, nullptr, &module), "anti-aliasing shader")) return false;
            VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            cpi.stage.module = module;
            cpi.stage.pName = "main";
            cpi.layout = post_layout_;
            const VkResult made = vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &cpi, nullptr, shader.pipeline);
            vkDestroyShaderModule(device_, module, nullptr);
            if (!Check(made, "anti-aliasing pipeline")) return false;
        }
    }
    // Earlier presents may still read the old images.
    {
        std::lock_guard<std::mutex> hold(g_queue_lock);
        vkDeviceWaitIdle(device_);
    }
    DestroyPostImages();
    struct Made { VkImage* image; VkDeviceMemory* memory; VkImageView* view; VkImageUsageFlags usage;
                  std::uint32_t width, height; };
    const Made made[2] = {
        {&post_in_, &post_in_memory_, &post_in_view_, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
         width, height},
        {&post_out_, &post_out_memory_, &post_out_view_, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
         out_width, out_height},
    };
    for (const Made& m : made) {
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = VK_FORMAT_R8G8B8A8_UNORM;
        ici.extent = {m.width, m.height, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = m.usage;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (!Check(vkCreateImage(device_, &ici, nullptr, m.image), "vkCreateImage (FXAA)")) return false;
        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(device_, *m.image, &req);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = FindMemory(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!Check(vkAllocateMemory(device_, &mai, nullptr, m.memory), "vkAllocateMemory (FXAA)")) return false;
        vkBindImageMemory(device_, *m.image, *m.memory, 0);
        VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vci.image = *m.image;
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format = VK_FORMAT_R8G8B8A8_UNORM;
        vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (!Check(vkCreateImageView(device_, &vci, nullptr, m.view), "vkCreateImageView (FXAA)")) return false;
    }
    const VkDescriptorImageInfo in{post_sampler_, post_in_view_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo out{VK_NULL_HANDLE, post_out_view_, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet writes[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
    writes[0].dstSet = writes[1].dstSet = post_set_;
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[0].pImageInfo = &in;
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[1].pImageInfo = &out;
    vkUpdateDescriptorSets(device_, 2, writes, 0, nullptr);
    post_in_width_ = width;
    post_in_height_ = height;
    post_out_width_ = out_width;
    post_out_height_ = out_height;
    post_failed_ = false;
    return true;
}

void VulkanDisplay::RecordPost(VkImage source, std::uint32_t width, std::uint32_t height, VkPipeline pipeline) {
    // The picture as RGBA (a blit converts the display's BGRA), to be sampled;
    // the last present's reads of both images done before they are written.
    Barrier(cmd_, post_in_, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkImageBlit region{};
    region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.dstSubresource = region.srcSubresource;
    region.srcOffsets[1] = {std::int32_t(width), std::int32_t(height), 1};
    region.dstOffsets[1] = region.srcOffsets[1];
    vkCmdBlitImage(cmd_, source, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, post_in_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   1, &region, VK_FILTER_NEAREST);
    Barrier(cmd_, post_in_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    Barrier(cmd_, post_out_, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, post_layout_, 0, 1, &post_set_, 0, nullptr);
    struct { float texel[2]; std::int32_t size[2]; } size{{1.0f / float(width), 1.0f / float(height)},
                                                         {std::int32_t(post_out_width_), std::int32_t(post_out_height_)}};
    vkCmdPushConstants(cmd_, post_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof size, &size);
    vkCmdDispatch(cmd_, (post_out_width_ + 7) / 8, (post_out_height_ + 7) / 8, 1);
    Barrier(cmd_, post_out_, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT,
            VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
}

void VulkanDisplay::DestroyCrtImages() {
    if (!device_) return;
    if (crt_in_view_) vkDestroyImageView(device_, crt_in_view_, nullptr);
    if (crt_out_view_) vkDestroyImageView(device_, crt_out_view_, nullptr);
    if (crt_in_) vkDestroyImage(device_, crt_in_, nullptr);
    if (crt_out_) vkDestroyImage(device_, crt_out_, nullptr);
    if (crt_in_memory_) vkFreeMemory(device_, crt_in_memory_, nullptr);
    if (crt_out_memory_) vkFreeMemory(device_, crt_out_memory_, nullptr);
    crt_in_view_ = crt_out_view_ = VK_NULL_HANDLE;
    crt_in_ = crt_out_ = VK_NULL_HANDLE;
    crt_in_memory_ = crt_out_memory_ = VK_NULL_HANDLE;
    crt_in_width_ = crt_in_height_ = crt_out_width_ = crt_out_height_ = 0;
}

bool VulkanDisplay::EnsureCrt(std::uint32_t width, std::uint32_t height, std::uint32_t out_width,
                              std::uint32_t out_height) {
    if (crt_failed_) return false;
    if (width == crt_in_width_ && height == crt_in_height_ && out_width == crt_out_width_ &&
        out_height == crt_out_height_ && crt_out_)
        return true;
    crt_failed_ = true;                     // until it is all made
    if (!crt_pipeline_) {
        // As the anti-aliasing passes: the picture sampled (linear, clamped),
        // the shown picture written.
        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (!Check(vkCreateSampler(device_, &sci, nullptr, &crt_sampler_), "vkCreateSampler (CRT)")) return false;
        VkDescriptorSetLayoutBinding bindings[2] = {};
        bindings[0].binding = 0;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[0].descriptorCount = 1;
        bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bindings[1].binding = 1;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        bindings[1].descriptorCount = 1;
        bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorSetLayoutCreateInfo lci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        lci.bindingCount = 2;
        lci.pBindings = bindings;
        if (!Check(vkCreateDescriptorSetLayout(device_, &lci, nullptr, &crt_set_layout_), "CRT set layout"))
            return false;
        const VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
                                               {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1}};
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpi.maxSets = 1;
        dpi.poolSizeCount = 2;
        dpi.pPoolSizes = sizes;
        if (!Check(vkCreateDescriptorPool(device_, &dpi, nullptr, &crt_descriptors_), "CRT descriptor pool"))
            return false;
        VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dai.descriptorPool = crt_descriptors_;
        dai.descriptorSetCount = 1;
        dai.pSetLayouts = &crt_set_layout_;
        if (!Check(vkAllocateDescriptorSets(device_, &dai, &crt_set_), "CRT descriptor set")) return false;
        const VkPushConstantRange params{VK_SHADER_STAGE_COMPUTE_BIT, 0, 48};   // [ZeroLabs 2026-12-14] + the flash and its colour
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &crt_set_layout_;
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &params;
        if (!Check(vkCreatePipelineLayout(device_, &pli, nullptr, &crt_layout_), "CRT pipeline layout"))
            return false;
        VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smi.codeSize = sizeof spirv_crt_comp;
        smi.pCode = spirv_crt_comp;
        VkShaderModule module = VK_NULL_HANDLE;
        if (!Check(vkCreateShaderModule(device_, &smi, nullptr, &module), "CRT shader")) return false;
        VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = module;
        cpi.stage.pName = "main";
        cpi.layout = crt_layout_;
        const VkResult made = vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &cpi, nullptr, &crt_pipeline_);
        vkDestroyShaderModule(device_, module, nullptr);
        if (!Check(made, "CRT pipeline")) return false;
    }
    // Earlier presents may still read the old images.
    {
        std::lock_guard<std::mutex> hold(g_queue_lock);
        vkDeviceWaitIdle(device_);
    }
    DestroyCrtImages();
    struct Made { VkImage* image; VkDeviceMemory* memory; VkImageView* view; VkImageUsageFlags usage;
                  std::uint32_t width, height; };
    const Made made[2] = {
        {&crt_in_, &crt_in_memory_, &crt_in_view_, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
         width, height},
        {&crt_out_, &crt_out_memory_, &crt_out_view_, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
         out_width, out_height},
    };
    for (const Made& m : made) {
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = VK_FORMAT_R8G8B8A8_UNORM;
        ici.extent = {m.width, m.height, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = m.usage;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (!Check(vkCreateImage(device_, &ici, nullptr, m.image), "vkCreateImage (CRT)")) return false;
        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(device_, *m.image, &req);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = FindMemory(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!Check(vkAllocateMemory(device_, &mai, nullptr, m.memory), "vkAllocateMemory (CRT)")) return false;
        vkBindImageMemory(device_, *m.image, *m.memory, 0);
        VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vci.image = *m.image;
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format = VK_FORMAT_R8G8B8A8_UNORM;
        vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (!Check(vkCreateImageView(device_, &vci, nullptr, m.view), "vkCreateImageView (CRT)")) return false;
    }
    const VkDescriptorImageInfo in{crt_sampler_, crt_in_view_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo out{VK_NULL_HANDLE, crt_out_view_, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet writes[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
    writes[0].dstSet = writes[1].dstSet = crt_set_;
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[0].pImageInfo = &in;
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[1].pImageInfo = &out;
    vkUpdateDescriptorSets(device_, 2, writes, 0, nullptr);
    crt_in_width_ = width;
    crt_in_height_ = height;
    crt_out_width_ = out_width;
    crt_out_height_ = out_height;
    crt_failed_ = false;
    return true;
}

void VulkanDisplay::RecordCrt(VkImage source, std::uint32_t width, std::uint32_t height, bool grille, bool beams,
                              float saturation, float flash, const float* flash_colour) {
    const float white[3] = {1.0f, 1.0f, 1.0f};
    if (flash_colour == nullptr) flash_colour = white;
    // The picture as RGBA (a blit converts the display's BGRA), to be sampled;
    // the last present's reads of both images done before they are written.
    Barrier(cmd_, crt_in_, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkImageBlit region{};
    region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.dstSubresource = region.srcSubresource;
    region.srcOffsets[1] = {std::int32_t(width), std::int32_t(height), 1};
    region.dstOffsets[1] = region.srcOffsets[1];
    vkCmdBlitImage(cmd_, source, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, crt_in_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   1, &region, VK_FILTER_NEAREST);
    Barrier(cmd_, crt_in_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    Barrier(cmd_, crt_out_, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, crt_pipeline_);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, crt_layout_, 0, 1, &crt_set_, 0, nullptr);
    // crt.comp's: the PS2's 448 lines; the grille at a quarter of the light.
    struct {
        float texel[2];
        std::int32_t size[2];
        float lines, mask, saturation, beams, flash;   // [ZeroLabs 2026-12-14] named; + the flash
        float flash_red, flash_green, flash_blue;
    } params{{1.0f / float(width), 1.0f / float(height)},
             {std::int32_t(crt_out_width_), std::int32_t(crt_out_height_)},
             448.0f, grille ? 0.25f : 0.0f, saturation, beams ? 1.0f : 0.0f, flash,
             flash_colour[0], flash_colour[1], flash_colour[2]};
    vkCmdPushConstants(cmd_, crt_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof params, &params);
    vkCmdDispatch(cmd_, (crt_out_width_ + 7) / 8, (crt_out_height_ + 7) / 8, 1);
    Barrier(cmd_, crt_out_, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT,
            VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
}

void VulkanDisplay::DestroyDeintImages() {
    Deinterlace& d = deint_;
    if (d.in_view) vkDestroyImageView(device_, d.in_view, nullptr);
    if (d.out_view) vkDestroyImageView(device_, d.out_view, nullptr);
    if (d.in) vkDestroyImage(device_, d.in, nullptr);
    if (d.out) vkDestroyImage(device_, d.out, nullptr);
    if (d.in_memory) vkFreeMemory(device_, d.in_memory, nullptr);
    if (d.out_memory) vkFreeMemory(device_, d.out_memory, nullptr);
    d.in_view = d.out_view = VK_NULL_HANDLE;
    d.in = d.out = VK_NULL_HANDLE;
    d.in_memory = d.out_memory = VK_NULL_HANDLE;
    d.width = d.height = 0;
}

bool VulkanDisplay::EnsureDeint(std::uint32_t width, std::uint32_t height) {
    Deinterlace& d = deint_;
    if (d.failed) return false;
    if (d.out && d.width == width && d.height == height) return true;
    d.failed = true;                        // until it is all made
    if (!d.pipeline) {
        // As crt.comp's: the woven picture read (texelFetch), the picture written.
        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = sci.minFilter = VK_FILTER_NEAREST;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (!Check(vkCreateSampler(device_, &sci, nullptr, &d.sampler), "vkCreateSampler (deinterlace)")) return false;
        VkDescriptorSetLayoutBinding bindings[2] = {};
        bindings[0].binding = 0;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[0].descriptorCount = 1;
        bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bindings[1].binding = 1;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        bindings[1].descriptorCount = 1;
        bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorSetLayoutCreateInfo lci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        lci.bindingCount = 2;
        lci.pBindings = bindings;
        if (!Check(vkCreateDescriptorSetLayout(device_, &lci, nullptr, &d.set_layout), "deinterlace set layout"))
            return false;
        const VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
                                               {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1}};
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpi.maxSets = 1;
        dpi.poolSizeCount = 2;
        dpi.pPoolSizes = sizes;
        if (!Check(vkCreateDescriptorPool(device_, &dpi, nullptr, &d.descriptors), "deinterlace descriptor pool"))
            return false;
        VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dai.descriptorPool = d.descriptors;
        dai.descriptorSetCount = 1;
        dai.pSetLayouts = &d.set_layout;
        if (!Check(vkAllocateDescriptorSets(device_, &dai, &d.set), "deinterlace descriptor set")) return false;
        const VkPushConstantRange params{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &d.set_layout;
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &params;
        if (!Check(vkCreatePipelineLayout(device_, &pli, nullptr, &d.layout), "deinterlace pipeline layout"))
            return false;
        VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smi.codeSize = sizeof spirv_deint_comp;
        smi.pCode = spirv_deint_comp;
        VkShaderModule module = VK_NULL_HANDLE;
        if (!Check(vkCreateShaderModule(device_, &smi, nullptr, &module), "deinterlace shader")) return false;
        VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = module;
        cpi.stage.pName = "main";
        cpi.layout = d.layout;
        const VkResult made = vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &cpi, nullptr, &d.pipeline);
        vkDestroyShaderModule(device_, module, nullptr);
        if (!Check(made, "deinterlace pipeline")) return false;
    }
    // Earlier pictures may still read the old images.
    {
        std::lock_guard<std::mutex> hold(g_queue_lock);
        vkDeviceWaitIdle(device_);
    }
    DestroyDeintImages();
    struct Made { VkImage* image; VkDeviceMemory* memory; VkImageView* view; VkImageUsageFlags usage; };
    const Made made[2] = {
        {&d.in, &d.in_memory, &d.in_view, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT},
        {&d.out, &d.out_memory, &d.out_view, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT},
    };
    for (const Made& m : made) {
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = VK_FORMAT_R8G8B8A8_UNORM;
        ici.extent = {width, height, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = m.usage;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (!Check(vkCreateImage(device_, &ici, nullptr, m.image), "vkCreateImage (deinterlace)")) return false;
        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(device_, *m.image, &req);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = FindMemory(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!Check(vkAllocateMemory(device_, &mai, nullptr, m.memory), "vkAllocateMemory (deinterlace)")) return false;
        vkBindImageMemory(device_, *m.image, *m.memory, 0);
        VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vci.image = *m.image;
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format = VK_FORMAT_R8G8B8A8_UNORM;
        vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (!Check(vkCreateImageView(device_, &vci, nullptr, m.view), "vkCreateImageView (deinterlace)")) return false;
    }
    const VkDescriptorImageInfo in{d.sampler, d.in_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo out{VK_NULL_HANDLE, d.out_view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet writes[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
    writes[0].dstSet = writes[1].dstSet = d.set;
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[0].pImageInfo = &in;
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[1].pImageInfo = &out;
    vkUpdateDescriptorSets(device_, 2, writes, 0, nullptr);
    d.width = width;
    d.height = height;
    d.failed = false;
    return true;
}

bool VulkanDisplay::MakeSmaaImage(int which, VkFormat format, std::uint32_t width, std::uint32_t height,
                                  VkImageUsageFlags usage) {
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = format;
    ici.extent = {width, height, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (!Check(vkCreateImage(device_, &ici, nullptr, &smaa_image_[which]), "vkCreateImage (SMAA)")) return false;
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(device_, smaa_image_[which], &req);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = FindMemory(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!Check(vkAllocateMemory(device_, &mai, nullptr, &smaa_memory_[which]), "vkAllocateMemory (SMAA)")) return false;
    vkBindImageMemory(device_, smaa_image_[which], smaa_memory_[which], 0);
    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = smaa_image_[which];
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = format;
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    return Check(vkCreateImageView(device_, &vci, nullptr, &smaa_view_[which]), "vkCreateImageView (SMAA)");
}

void VulkanDisplay::DestroySmaa() {
    if (!device_) return;
    for (int i = 0; i < kSmaaImages; ++i) {
        if (smaa_view_[i]) vkDestroyImageView(device_, smaa_view_[i], nullptr);
        if (smaa_image_[i]) vkDestroyImage(device_, smaa_image_[i], nullptr);
        if (smaa_memory_[i]) vkFreeMemory(device_, smaa_memory_[i], nullptr);
        smaa_view_[i] = VK_NULL_HANDLE;
        smaa_image_[i] = VK_NULL_HANDLE;
        smaa_memory_[i] = VK_NULL_HANDLE;
    }
    for (VkPipeline& p : smaa_pipelines_)
        if (p) vkDestroyPipeline(device_, p, nullptr), p = VK_NULL_HANDLE;
    if (smaa_layout_) vkDestroyPipelineLayout(device_, smaa_layout_, nullptr);
    if (smaa_descriptors_) vkDestroyDescriptorPool(device_, smaa_descriptors_, nullptr);
    if (smaa_set_layout_) vkDestroyDescriptorSetLayout(device_, smaa_set_layout_, nullptr);
    if (smaa_point_) vkDestroySampler(device_, smaa_point_, nullptr);
    if (smaa_staging_) vkDestroyBuffer(device_, smaa_staging_, nullptr);
    if (smaa_staging_memory_) vkFreeMemory(device_, smaa_staging_memory_, nullptr);
    smaa_layout_ = VK_NULL_HANDLE;
    smaa_descriptors_ = VK_NULL_HANDLE;
    smaa_set_layout_ = VK_NULL_HANDLE;
    smaa_point_ = VK_NULL_HANDLE;
    smaa_staging_ = VK_NULL_HANDLE;
    smaa_staging_memory_ = VK_NULL_HANDLE;
}

bool VulkanDisplay::EnsureSmaa(std::uint32_t width, std::uint32_t height) {
    if (smaa_failed_) return false;
    if (width == smaa_width_ && height == smaa_height_ && smaa_for_in_ == post_in_view_ && smaa_image_[kSmaaEdges])
        return true;
    smaa_failed_ = true;                    // until it is all made
    if (!smaa_pipelines_[0]) {
        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = sci.minFilter = VK_FILTER_NEAREST;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (!Check(vkCreateSampler(device_, &sci, nullptr, &smaa_point_), "vkCreateSampler (SMAA)")) return false;
        VkDescriptorSetLayoutBinding bindings[4] = {};
        for (std::uint32_t i = 0; i < 4; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = i < 3 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo lci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        lci.bindingCount = 4;
        lci.pBindings = bindings;
        if (!Check(vkCreateDescriptorSetLayout(device_, &lci, nullptr, &smaa_set_layout_), "SMAA set layout"))
            return false;
        const VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 9},
                                               {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 3}};
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpi.maxSets = 3;
        dpi.poolSizeCount = 2;
        dpi.pPoolSizes = sizes;
        if (!Check(vkCreateDescriptorPool(device_, &dpi, nullptr, &smaa_descriptors_), "SMAA descriptor pool"))
            return false;
        const VkDescriptorSetLayout layouts[3] = {smaa_set_layout_, smaa_set_layout_, smaa_set_layout_};
        VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dai.descriptorPool = smaa_descriptors_;
        dai.descriptorSetCount = 3;
        dai.pSetLayouts = layouts;
        if (!Check(vkAllocateDescriptorSets(device_, &dai, smaa_sets_), "SMAA descriptor sets")) return false;
        const VkPushConstantRange metrics{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &smaa_set_layout_;
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &metrics;
        if (!Check(vkCreatePipelineLayout(device_, &pli, nullptr, &smaa_layout_), "SMAA pipeline layout")) return false;
        const struct { const std::uint32_t* code; std::size_t bytes; } shaders[3] = {
            {spirv_smaa_edges_comp, sizeof spirv_smaa_edges_comp},
            {spirv_smaa_weights_comp, sizeof spirv_smaa_weights_comp},
            {spirv_smaa_blend_comp, sizeof spirv_smaa_blend_comp},
        };
        for (int i = 0; i < 3; ++i) {
            VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            smi.codeSize = shaders[i].bytes;
            smi.pCode = shaders[i].code;
            VkShaderModule module = VK_NULL_HANDLE;
            if (!Check(vkCreateShaderModule(device_, &smi, nullptr, &module), "SMAA shader")) return false;
            VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            cpi.stage.module = module;
            cpi.stage.pName = "main";
            cpi.layout = smaa_layout_;
            const VkResult made = vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &cpi, nullptr, &smaa_pipelines_[i]);
            vkDestroyShaderModule(device_, module, nullptr);
            if (!Check(made, "SMAA pipeline")) return false;
        }
        // The tables: their images, and their bytes in a staging buffer
        // (RecordSmaa copies them over the first time).
        const VkImageUsageFlags table = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        if (!MakeSmaaImage(kSmaaArea, VK_FORMAT_R8G8_UNORM, AREATEX_WIDTH, AREATEX_HEIGHT, table) ||
            !MakeSmaaImage(kSmaaSearch, VK_FORMAT_R8_UNORM, SEARCHTEX_WIDTH, SEARCHTEX_HEIGHT, table))
            return false;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = sizeof areaTexBytes + sizeof searchTexBytes;
        bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        if (!Check(vkCreateBuffer(device_, &bci, nullptr, &smaa_staging_), "SMAA staging buffer")) return false;
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(device_, smaa_staging_, &req);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = FindMemory(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!Check(vkAllocateMemory(device_, &mai, nullptr, &smaa_staging_memory_), "SMAA staging memory")) return false;
        vkBindBufferMemory(device_, smaa_staging_, smaa_staging_memory_, 0);
        void* mapped = nullptr;
        if (!Check(vkMapMemory(device_, smaa_staging_memory_, 0, bci.size, 0, &mapped), "SMAA staging map")) return false;
        std::memcpy(mapped, areaTexBytes, sizeof areaTexBytes);
        std::memcpy(static_cast<char*>(mapped) + sizeof areaTexBytes, searchTexBytes, sizeof searchTexBytes);
        vkUnmapMemory(device_, smaa_staging_memory_);
    }
    // Earlier presents may still read the old images.
    {
        std::lock_guard<std::mutex> hold(g_queue_lock);
        vkDeviceWaitIdle(device_);
    }
    for (int which : {int(kSmaaEdges), int(kSmaaWeights)}) {
        if (smaa_view_[which]) vkDestroyImageView(device_, smaa_view_[which], nullptr);
        if (smaa_image_[which]) vkDestroyImage(device_, smaa_image_[which], nullptr);
        if (smaa_memory_[which]) vkFreeMemory(device_, smaa_memory_[which], nullptr);
        smaa_view_[which] = VK_NULL_HANDLE;
        smaa_image_[which] = VK_NULL_HANDLE;
        smaa_memory_[which] = VK_NULL_HANDLE;
        if (!MakeSmaaImage(which, VK_FORMAT_R8G8B8A8_UNORM, width, height,
                           VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT))
            return false;
    }
    // Each pass's set: its inputs (sampled; one unused stands for the
    // others) and its output.
    const VkImageLayout read = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    const VkDescriptorImageInfo colour{post_sampler_, post_in_view_, read};
    const VkDescriptorImageInfo edges{post_sampler_, smaa_view_[kSmaaEdges], read};
    const VkDescriptorImageInfo weights{post_sampler_, smaa_view_[kSmaaWeights], read};
    const VkDescriptorImageInfo area{post_sampler_, smaa_view_[kSmaaArea], read};
    const VkDescriptorImageInfo search{smaa_point_, smaa_view_[kSmaaSearch], read};
    const VkDescriptorImageInfo out_edges{VK_NULL_HANDLE, smaa_view_[kSmaaEdges], VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo out_weights{VK_NULL_HANDLE, smaa_view_[kSmaaWeights], VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo out_picture{VK_NULL_HANDLE, post_out_view_, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo* inputs[3][4] = {{&colour, &colour, &colour, &out_edges},
                                                 {&edges, &area, &search, &out_weights},
                                                 {&colour, &weights, &colour, &out_picture}};
    VkWriteDescriptorSet writes[12] = {};
    for (int set = 0; set < 3; ++set)
        for (std::uint32_t b = 0; b < 4; ++b) {
            VkWriteDescriptorSet& w = writes[set * 4 + b];
            w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w.dstSet = smaa_sets_[set];
            w.dstBinding = b;
            w.descriptorCount = 1;
            w.descriptorType = b < 3 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            w.pImageInfo = inputs[set][b];
        }
    vkUpdateDescriptorSets(device_, 12, writes, 0, nullptr);
    smaa_width_ = width;
    smaa_height_ = height;
    smaa_for_in_ = post_in_view_;
    smaa_failed_ = false;
    return true;
}

void VulkanDisplay::RecordSmaa(VkImage source, std::uint32_t width, std::uint32_t height) {
    // The picture as RGBA, to be sampled (as RecordPost).
    Barrier(cmd_, post_in_, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkImageBlit region{};
    region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.dstSubresource = region.srcSubresource;
    region.srcOffsets[1] = {std::int32_t(width), std::int32_t(height), 1};
    region.dstOffsets[1] = region.srcOffsets[1];
    vkCmdBlitImage(cmd_, source, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, post_in_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   1, &region, VK_FILTER_NEAREST);
    Barrier(cmd_, post_in_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    if (!smaa_tables_sent_) {
        const struct { int which; VkDeviceSize offset; std::uint32_t w, h; } tables[2] = {
            {kSmaaArea, 0, AREATEX_WIDTH, AREATEX_HEIGHT},
            {kSmaaSearch, sizeof areaTexBytes, SEARCHTEX_WIDTH, SEARCHTEX_HEIGHT}};
        for (const auto& t : tables) {
            Barrier(cmd_, smaa_image_[t.which], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
                    VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
            VkBufferImageCopy copy{};
            copy.bufferOffset = t.offset;
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = {t.w, t.h, 1};
            vkCmdCopyBufferToImage(cmd_, smaa_staging_, smaa_image_[t.which], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                                   &copy);
            Barrier(cmd_, smaa_image_[t.which], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }
        smaa_tables_sent_ = true;
    }
    const float metrics[4] = {1.0f / float(width), 1.0f / float(height), float(width), float(height)};
    const VkImage outputs[3] = {smaa_image_[kSmaaEdges], smaa_image_[kSmaaWeights], post_out_};
    for (int pass = 0; pass < 3; ++pass) {
        Barrier(cmd_, outputs[pass], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, smaa_pipelines_[pass]);
        vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, smaa_layout_, 0, 1, &smaa_sets_[pass], 0, nullptr);
        vkCmdPushConstants(cmd_, smaa_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof metrics, metrics);
        vkCmdDispatch(cmd_, (width + 7) / 8, (height + 7) / 8, 1);
        if (pass < 2)                       // read by the next pass
            Barrier(cmd_, outputs[pass], VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }
    Barrier(cmd_, post_out_, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT,
            VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
}

bool VulkanDisplay::FinishPresent(std::uint32_t index, VkImage source, std::uint32_t width, std::uint32_t height) {
    const VkImage target = images_[index];
    Barrier(cmd_, target, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    const VkClearColorValue black{};
    const VkImageSubresourceRange all{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(cmd_, target, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &all);
    // 4:3 as a television shows it, 16:9, or the window's own shape (SetAspect),
    // centred in the window.
    std::int32_t w = std::int32_t(extent_.width), h = std::int32_t(extent_.height);
    std::int32_t dw = w, dh = h;
    const float aspect = aspect_.load();
    if (aspect > 0.0f) {
        if (float(w) > float(h) * aspect) dw = std::int32_t(float(h) * aspect + 0.5f);
        else dh = std::int32_t(float(w) / aspect + 0.5f);
    }
    const std::int32_t x0 = (w - dw) / 2, y0 = (h - dh) / 2;
    shown_x0_.store(x0);
    shown_y0_.store(y0);
    shown_w_.store(std::max(dw, 1));
    shown_h_.store(std::max(dh, 1));
    // Anti-aliasing: FXAA at the picture's size; supersampling's picture,
    // larger than shown, averaged down to the shown size (then copied 1:1).
    const AntiAliasing mode = AntiAliasing(anti_aliasing_.load());
    const bool larger = width > std::uint32_t(dw) || height > std::uint32_t(dh);
    if (mode == AntiAliasing::kFxaa && EnsurePost(width, height, width, height)) {
        RecordPost(source, width, height, fxaa_pipeline_);
        source = post_out_;
    } else if (mode == AntiAliasing::kSmaa && EnsurePost(width, height, width, height) && EnsureSmaa(width, height)) {
        RecordSmaa(source, width, height);
        source = post_out_;
    } else if (mode == AntiAliasing::kDownsample && larger && dw > 0 && dh > 0 &&
               EnsurePost(width, height, std::uint32_t(dw), std::uint32_t(dh))) {
        RecordPost(source, width, height, downsample_pipeline_);
        source = post_out_;
        width = std::uint32_t(dw);
        height = std::uint32_t(dh);
    }
    // The CRT filter: after the anti-aliasing, at the shown size (its lines
    // drawn in the window's own pixels), copied to the window 1:1.
    // [ZeroLabs 2026-12-14] It runs for a picture made partly gray too
    // (SetPictureSaturation), the CRT's beams then left out.
    const CrtFilter crt = CrtFilter(crt_filter_.load());
    const float saturation = std::clamp(picture_saturation_.load(), 0.0f, 1.0f);
    const bool gray = saturation < 0.999f;
    // [ZeroLabs 2026-12-14] And for a flash (SetPictureFlash).
    const float flash = std::clamp(picture_flash_.load(), 0.0f, 1.0f);
    const bool flashing = flash > 0.001f;
    if ((crt != CrtFilter::kOff || gray || flashing) && dw > 0 && dh > 0 &&
        EnsureCrt(width, height, std::uint32_t(dw), std::uint32_t(dh))) {
        const float flash_colour[3] = {picture_flash_red_.load(), picture_flash_green_.load(), picture_flash_blue_.load()};
        RecordCrt(source, width, height, crt == CrtFilter::kGrille, crt != CrtFilter::kOff, saturation, flash,
                  flash_colour);
        source = crt_out_;
        width = std::uint32_t(dw);
        height = std::uint32_t(dh);
    }
    VkImageBlit blit{};
    blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.srcOffsets[1] = {std::int32_t(width), std::int32_t(height), 1};
    blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.dstOffsets[0] = {x0, y0, 0};
    blit.dstOffsets[1] = {x0 + dw, y0 + dh, 1};
    // Into the ring of the last pictures shown too: this path (a software
    // picture, a target shown directly) showed the junk after a skipped movie,
    // and the ring had kept only the paced path's pictures.
    RecordRecent(cmd_, source, width, height, 'f');
    vkCmdBlitImage(cmd_, source, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, target,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
    DrawPictureOverlay(target, x0, y0, dw, dh);
    DrawOverlay(target);
    Barrier(cmd_, target, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
            VK_ACCESS_TRANSFER_WRITE_BIT, 0, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    return true;
}

bool VulkanDisplay::Present(const std::uint32_t* pixels, std::uint32_t width, std::uint32_t height) {
    if (!width || !height) return !closed_;
    // [ZeroLabs 2026-11-15] A CPU picture: none for ShowAgain to show again.
    {
        std::lock_guard<std::mutex> hold_paced(paced_lock_);
        last_shown_ = -1;
        direct_image_ = 0;
    }
    std::lock_guard<std::mutex> hold(present_lock_);
    std::uint32_t index = 0;
    bool ok = true;
    if (!BeginPresent(&index, &ok)) return ok;
    if (!EnsurePicture(width, height)) {
        HoldPresent(index);
        return false;
    }
    // One staging buffer and picture for all: what an earlier present still
    // copies from goes first.
    for (int i = 0; i < kInFlight; ++i)
        if (i != slot_) vkWaitForFences(device_, 1, &fences_[i], VK_TRUE, UINT64_MAX);
    std::memcpy(mapped_, pixels, std::size_t(width) * height * 4);
    Barrier(cmd_, picture_, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkBufferImageCopy copy{};
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageExtent = {width, height, 1};
    vkCmdCopyBufferToImage(cmd_, staging_, picture_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    Barrier(cmd_, picture_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT);
    FinishPresent(index, picture_, width, height);
    return Submit(index);
}

bool VulkanDisplay::PresentImage(std::uint64_t image, int layout, std::uint32_t width, std::uint32_t height) {
    if (!width || !height || !image) return !closed_;
    std::lock_guard<std::mutex> hold(present_lock_);
    std::uint32_t index = 0;
    bool ok = true;
    if (!BeginPresent(&index, &ok)) return ok;
    const VkImage source = reinterpret_cast<VkImage>(image);
    const VkImageLayout kept = VkImageLayout(layout);
    // Whatever drew it was submitted before on this queue: a barrier from
    // all of it, and back to the layout its renderer has it in.
    Barrier(cmd_, source, kept, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_MEMORY_WRITE_BIT,
            VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    FinishPresent(index, source, width, height);
    Barrier(cmd_, source, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, kept, VK_ACCESS_TRANSFER_READ_BIT,
            VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    // [ZeroLabs 2026-11-15] Kept for ShowAgain (with frame pacing off, the
    // panel's changes never reached the screen).
    {
        std::lock_guard<std::mutex> hold_paced(paced_lock_);
        last_shown_ = -1;
        direct_image_ = image;
        direct_layout_ = layout;
        direct_width_ = width;
        direct_height_ = height;
    }
    return Submit(index);
}

bool VulkanDisplay::EnsurePaced(std::uint32_t width, std::uint32_t height) {
    if (width == paced_width_ && height == paced_height_ && paced_[0].image) return true;
    {
        std::unique_lock<std::mutex> hold(paced_lock_);
        ready_.clear();
        paced_wake_.wait(hold, [&] { return taken_ < 0; });   // none being shown
    }
    {
        std::lock_guard<std::mutex> hold(g_queue_lock);
        vkDeviceWaitIdle(device_);
    }
    DestroyPaced();
    if (!copy_pool_) {
        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pci.queueFamilyIndex = family_;
        if (!Check(vkCreateCommandPool(device_, &pci, nullptr, &copy_pool_), "vkCreateCommandPool")) return false;
    }
    for (PacedPicture& p : paced_) {
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = VK_FORMAT_B8G8R8A8_UNORM;
        ici.extent = {width, height, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (!Check(vkCreateImage(device_, &ici, nullptr, &p.image), "vkCreateImage (paced)")) return false;
        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(device_, p.image, &req);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = FindMemory(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!Check(vkAllocateMemory(device_, &mai, nullptr, &p.memory), "vkAllocateMemory (paced)")) return false;
        vkBindImageMemory(device_, p.image, p.memory, 0);
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = copy_pool_;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        if (!Check(vkAllocateCommandBuffers(device_, &cai, &p.copy), "vkAllocateCommandBuffers (paced)")) return false;
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        if (!Check(vkCreateFence(device_, &fci, nullptr, &p.copied), "vkCreateFence (paced)")) return false;
    }
    paced_width_ = width;
    paced_height_ = height;
    if (!present_thread_.joinable()) present_thread_ = std::thread([this] { PresentLoop(); });
    return true;
}

bool VulkanDisplay::EnsureRecent() {
    static const bool off = std::getenv("PS2HOST_RECENT_PICTURES") && std::getenv("PS2HOST_RECENT_PICTURES")[0] == '0';
    if (off || recent_failed_) return false;
    if (recent_made_) return true;
    if (const char* wanted = std::getenv("PS2HOST_RECENT_PICTURES")) {
        const int n = std::atoi(wanted);
        if (n > 0) recent_slots_ = std::min(n, kRecent);
    }
    for (int i = 0; i < recent_slots_; ++i) {
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = VK_FORMAT_B8G8R8A8_UNORM;
        ici.extent = {kRecentWidth, kRecentHeight, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vkCreateImage(device_, &ici, nullptr, &recent_[i]) != VK_SUCCESS) {
            recent_failed_ = true;
            return false;
        }
        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(device_, recent_[i], &req);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = FindMemory(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (vkAllocateMemory(device_, &mai, nullptr, &recent_memory_[i]) != VK_SUCCESS) {
            recent_failed_ = true;
            return false;
        }
        vkBindImageMemory(device_, recent_[i], recent_memory_[i], 0);
    }
    recent_made_ = true;
    return true;
}

/* The picture just copied for the window (`source`, in TRANSFER_SRC layout,
   width x height at the internal resolution) into the next ring slot. */
void VulkanDisplay::RecordRecent(VkCommandBuffer cmd, VkImage source, std::uint32_t width, std::uint32_t height,
                                 char path) {
    std::lock_guard<std::mutex> hold(recent_lock_);
    if (!EnsureRecent()) return;
    const VkImage slot = recent_[recent_next_];
    Barrier(cmd, slot, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkImageBlit r{};
    r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.dstSubresource = r.srcSubresource;
    r.srcOffsets[1] = {std::int32_t(width), std::int32_t(height), 1};
    r.dstOffsets[1] = {std::int32_t(kRecentWidth), std::int32_t(kRecentHeight), 1};
    vkCmdBlitImage(cmd, source, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, slot, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                   &r, VK_FILTER_LINEAR);
    Barrier(cmd, slot, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT);
    recent_frame_[recent_next_] = recent_shown_++;
    recent_path_[recent_next_] = path;
    recent_tag_[recent_next_] = frame_tag_.load();
    recent_size_[recent_next_][0] = width;
    recent_size_[recent_next_][1] = height;
    recent_next_ = (recent_next_ + 1) % recent_slots_;
    recent_count_ = std::min(recent_count_ + 1, recent_slots_);
}

void VulkanDisplay::SaveRecentPictures(const std::string& dir) {
    std::lock_guard<std::mutex> hold(recent_lock_);
    if (!recent_made_ || recent_count_ == 0) return;
    {
        std::lock_guard<std::mutex> queue(g_queue_lock);
        vkDeviceWaitIdle(device_);
    }
    const VkDeviceSize bytes = VkDeviceSize(kRecentWidth) * kRecentHeight * 4;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = bytes;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (vkCreateBuffer(device_, &bci, nullptr, &buffer) != VK_SUCCESS) return;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device_, buffer, &req);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex =
        FindMemory(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (vkAllocateMemory(device_, &mai, nullptr, &memory) != VK_SUCCESS) {
        vkDestroyBuffer(device_, buffer, nullptr);
        return;
    }
    vkBindBufferMemory(device_, buffer, memory, 0);
    void* mapped = nullptr;
    vkMapMemory(device_, memory, 0, bytes, 0, &mapped);
    // A pool of its own: the paced pictures' (copy_pool_) exists only once
    // that path has run - a capture without it crashed here.
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = family_;
    if (vkCreateCommandPool(device_, &pci, nullptr, &pool) != VK_SUCCESS) {
        vkUnmapMemory(device_, memory);
        vkFreeMemory(device_, memory, nullptr);
        vkDestroyBuffer(device_, buffer, nullptr);
        return;
    }
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(device_, &cai, &cmd);
    const int first = (recent_next_ - recent_count_ + recent_slots_) % recent_slots_;
    for (int n = 0; n < recent_count_; ++n) {
        const int i = (first + n) % recent_slots_;
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &begin);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {kRecentWidth, kRecentHeight, 1};
        vkCmdCopyImageToBuffer(cmd, recent_[i], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer, 1, &copy);
        vkEndCommandBuffer(cmd);
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmd;
        {
            std::lock_guard<std::mutex> queue(g_queue_lock);
            vkQueueSubmit(queue_, 1, &submit, VK_NULL_HANDLE);
            vkQueueWaitIdle(queue_);
        }
        char name[64];
        std::snprintf(name, sizeof name, "/recent_%03d_frame_%llu_shown_%llu_%c_%ux%u.bmp", n,
                      (unsigned long long)recent_tag_[i], (unsigned long long)recent_frame_[i],
                      recent_path_[i], unsigned(recent_size_[i][0]), unsigned(recent_size_[i][1]));
        if (std::FILE* f = std::fopen((dir + name).c_str(), "wb")) {
            // A 32-bit BMP, rows top-down (negative height), BGRA as the image has it.
            const std::uint32_t file_size = 54 + std::uint32_t(bytes), data_offset = 54, info_size = 40;
            const std::int32_t bmp_width = std::int32_t(kRecentWidth), bmp_height = -std::int32_t(kRecentHeight);
            const std::uint16_t planes = 1, bits = 32;
            unsigned char header[54] = {'B', 'M'};
            std::memcpy(header + 2, &file_size, 4);
            std::memcpy(header + 10, &data_offset, 4);
            std::memcpy(header + 14, &info_size, 4);
            std::memcpy(header + 18, &bmp_width, 4);
            std::memcpy(header + 22, &bmp_height, 4);
            std::memcpy(header + 26, &planes, 2);
            std::memcpy(header + 28, &bits, 2);
            std::fwrite(header, 1, sizeof header, f);
            std::fwrite(mapped, 1, std::size_t(bytes), f);
            std::fclose(f);
        }
    }
    vkFreeCommandBuffers(device_, pool, 1, &cmd);
    vkDestroyCommandPool(device_, pool, nullptr);
    vkUnmapMemory(device_, memory);
    vkFreeMemory(device_, memory, nullptr);
    vkDestroyBuffer(device_, buffer, nullptr);
    std::fprintf(stderr, "[capture] the last %d pictures shown written to %s (recent_*.bmp)\n", recent_count_,
                 dir.c_str());
}

void VulkanDisplay::DestroyPaced() {
    if (!device_) return;
    for (PacedPicture& p : paced_) {
        if (p.copied) vkDestroyFence(device_, p.copied, nullptr);
        if (p.copy) vkFreeCommandBuffers(device_, copy_pool_, 1, &p.copy);
        if (p.image) vkDestroyImage(device_, p.image, nullptr);
        if (p.memory) vkFreeMemory(device_, p.memory, nullptr);
        p = PacedPicture{};
    }
    paced_width_ = paced_height_ = 0;
}

bool VulkanDisplay::PresentImageAt(std::uint64_t image, int layout, std::uint32_t width, std::uint32_t height,
                                   std::uint64_t due_ns) {
    return PresentImageRowsAt(image, layout, 0, width, height, due_ns, -1, 1);
}

bool VulkanDisplay::PresentImageRowsAt(std::uint64_t image, int layout, std::uint32_t top, std::uint32_t width,
                                       std::uint32_t height, std::uint64_t due_ns, int blend_top,
                                       std::uint32_t line_rows) {
    if (!width || !height || !image) return !closed_;
    if (closed_) return false;
    const bool blend = blend_top >= 0;
    // Woven: both fields' lines, twice the rows.
    const std::uint32_t shown_height = blend ? height * 2 : height;
    if (!EnsurePaced(width, shown_height)) return false;
    // A picture neither waiting to be shown nor being shown - or, with all
    // of them waiting, the oldest waiting (its turn is lost: the shown
    // picture keeps no more than two frames behind). What the GPU still
    // reads of it (an earlier present's blit, submitted before) goes first,
    // by the queue's order and the copy's barrier.
    int slot = -1;
    {
        std::lock_guard<std::mutex> hold(paced_lock_);
        for (int i = 0; i < kPaced && slot < 0; ++i)
            if (i != taken_ && std::find(ready_.begin(), ready_.end(), i) == ready_.end()) slot = i;
        if (slot < 0) {
            slot = ready_.front();
            ready_.pop_front();
            if (observer_) observer_(paced_[slot].due_ns, 0, true);     // its turn lost
        }
    }
    PacedPicture& p = paced_[slot];
    vkWaitForFences(device_, 1, &p.copied, VK_TRUE, UINT64_MAX);    // its command buffer, from last time
    vkResetFences(device_, 1, &p.copied);
    vkResetCommandBuffer(p.copy, 0);
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(p.copy, &begin);
    const VkImage source = reinterpret_cast<VkImage>(image);
    const VkImageLayout kept = VkImageLayout(layout);
    Barrier(p.copy, source, kept, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_MEMORY_WRITE_BIT,
            VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    Barrier(p.copy, p.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    // A blit, not a copy: the renderer's targets are RGBA and these BGRA (a
    // copy takes the bytes as they are - red and blue swapped).
    // From row `top` of the target, to the top of the picture.
    const std::int32_t w = std::int32_t(width);
    const std::int32_t h = std::int32_t(height);
    auto region = [&](std::int32_t src_from, std::int32_t src_to, std::int32_t dst_from, std::int32_t dst_to) {
        VkImageBlit r{};
        r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.dstSubresource = r.srcSubresource;
        r.srcOffsets[0] = {0, src_from, 0};
        r.srcOffsets[1] = {w, src_to, 1};
        r.dstOffsets[0] = {0, dst_from, 0};
        r.dstOffsets[1] = {w, dst_to, 1};
        return r;
    };
    if (!blend) {
        const VkImageBlit whole = region(std::int32_t(top), std::int32_t(top) + h, 0, h);
        vkCmdBlitImage(p.copy, source, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, p.image,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &whole, VK_FILTER_NEAREST);
    } else {
        // Weave (as an interlaced television shows them): field line L of
        // the upper field (the one higher in the target - the same field
        // whichever is shown now, so the picture never swaps) at frame line
        // 2L, the lower field's at 2L+1; a field line is `line_rows` rows.
        // Halving the woven picture instead (PCSX2's Blend) averaged each
        // pair of lines: half the detail - the opening movie's text soft
        // beside PCSX2's.
        const std::int32_t k = std::int32_t(std::max<std::uint32_t>(line_rows, 1));
        const std::int32_t upper = std::min<std::int32_t>(std::int32_t(top), blend_top);
        const std::int32_t lower = std::max<std::int32_t>(std::int32_t(top), blend_top);
        std::vector<VkImageBlit> rows;
        rows.reserve(std::size_t(h / k + 1) * 2);
        for (std::int32_t line = 0; line * k < h; ++line) {
            const std::int32_t from = line * k;
            const std::int32_t to = std::min(from + k, h);
            rows.push_back(region(upper + from, upper + to, 2 * from, 2 * from + (to - from)));
            rows.push_back(region(lower + from, lower + to, 2 * from + k, 2 * from + k + (to - from)));
        }
        // Woven as they are, the field not shown striped what was in the
        // shown one alone (Dirge of Cerberus's subtitles) and showed what it
        // alone held (a skipped movie's leftovers): through deint.comp, its
        // lines limited by the shown field's beside them.
        if (EnsureDeint(width, shown_height)) {
            Deinterlace& d = deint_;
            Barrier(p.copy, d.in, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
                    VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
            vkCmdBlitImage(p.copy, source, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, d.in,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, std::uint32_t(rows.size()), rows.data(),
                           VK_FILTER_NEAREST);
            Barrier(p.copy, d.in, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            Barrier(p.copy, d.out, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            vkCmdBindPipeline(p.copy, VK_PIPELINE_BIND_POINT_COMPUTE, d.pipeline);
            vkCmdBindDescriptorSets(p.copy, VK_PIPELINE_BIND_POINT_COMPUTE, d.layout, 0, 1, &d.set, 0, nullptr);
            // deint.comp's: the woven size, a field line's rows, which field is shown.
            const std::int32_t shown_parity = std::int32_t(top) == upper ? 0 : 1;
            const std::int32_t params[4] = {w, std::int32_t(shown_height), k, shown_parity};
            vkCmdPushConstants(p.copy, d.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof params, params);
            vkCmdDispatch(p.copy, (width + 7) / 8, (shown_height + 7) / 8, 1);
            Barrier(p.copy, d.out, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT);
            const VkImageBlit whole = region(0, std::int32_t(shown_height), 0, std::int32_t(shown_height));
            vkCmdBlitImage(p.copy, d.out, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, p.image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &whole, VK_FILTER_NEAREST);
        } else {
            vkCmdBlitImage(p.copy, source, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, p.image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, std::uint32_t(rows.size()), rows.data(),
                           VK_FILTER_NEAREST);
        }
    }
    Barrier(p.copy, p.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT);
    Barrier(p.copy, source, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, kept, VK_ACCESS_TRANSFER_READ_BIT,
            VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    RecordRecent(p.copy, p.image, width, shown_height, 'p');    // into the ring of the last pictures shown
    // PS2HOST_SHOWN_DUMP=<folder>: each picture as it goes to the window,
    // after this copy, saved as shown_<n>.bmp - to check what the player
    // sees rather than what local memory holds. Slow (it waits for the GPU).
    static const char* const dump_dir = std::getenv("PS2HOST_SHOWN_DUMP");
    static VkBuffer dump_buffer = VK_NULL_HANDLE;
    static VkDeviceMemory dump_memory = VK_NULL_HANDLE;
    static VkDeviceSize dump_bytes = 0;
    static void* dump_mapped = nullptr;
    static unsigned dump_count = 0;
    // PS2HOST_SHOWN_DUMP_FROM=n, PS2HOST_SHOWN_DUMP_LIMIT=m: only pictures n to
    // n+m-1 (counted from the first shown), each named by its number.
    static const unsigned dump_from = std::getenv("PS2HOST_SHOWN_DUMP_FROM")
                                          ? unsigned(std::atoi(std::getenv("PS2HOST_SHOWN_DUMP_FROM"))) : 0u;
    static const unsigned dump_limit = std::getenv("PS2HOST_SHOWN_DUMP_LIMIT")
                                           ? unsigned(std::atoi(std::getenv("PS2HOST_SHOWN_DUMP_LIMIT"))) : ~0u;
    static unsigned shown_count = 0;
    const unsigned shown_index = shown_count++;
    if (dump_dir && shown_index % 300 == 0) std::fprintf(stderr, "[shown] picture %u\n", shown_index);
    const bool dump_wanted = shown_index >= dump_from && shown_index - dump_from < dump_limit;
    if (dump_wanted) dump_count = shown_index;
    const VkDeviceSize picture_bytes = VkDeviceSize(width) * shown_height * 4;
    bool dumping = false;
    if (dump_dir && dump_wanted) {
        if (dump_bytes < picture_bytes) {
            if (dump_buffer) vkDestroyBuffer(device_, dump_buffer, nullptr);
            if (dump_memory) vkFreeMemory(device_, dump_memory, nullptr);
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bci.size = picture_bytes;
            bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            vkCreateBuffer(device_, &bci, nullptr, &dump_buffer);
            VkMemoryRequirements req;
            vkGetBufferMemoryRequirements(device_, dump_buffer, &req);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            mai.allocationSize = req.size;
            mai.memoryTypeIndex = FindMemory(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            vkAllocateMemory(device_, &mai, nullptr, &dump_memory);
            vkBindBufferMemory(device_, dump_buffer, dump_memory, 0);
            vkMapMemory(device_, dump_memory, 0, picture_bytes, 0, &dump_mapped);
            dump_bytes = picture_bytes;
        }
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {width, shown_height, 1};
        vkCmdCopyImageToBuffer(p.copy, p.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dump_buffer, 1, &copy);
        dumping = true;
    }
    vkEndCommandBuffer(p.copy);
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &p.copy;
    {
        std::lock_guard<std::mutex> hold(g_queue_lock);
        if (!Check(vkQueueSubmit(queue_, 1, &submit, p.copied), "vkQueueSubmit (paced)")) return false;
    }
    if (dumping) {
        vkWaitForFences(device_, 1, &p.copied, VK_TRUE, UINT64_MAX);
        const std::string path = std::string(dump_dir) + "/shown_" + std::to_string(dump_count++) + ".bmp";
        if (std::FILE* f = std::fopen(path.c_str(), "wb")) {
            // A 32-bit BMP, rows top-down (negative height); BGRA as the image has it.
            const std::uint32_t file_size = 54 + std::uint32_t(picture_bytes);
            unsigned char header[54] = {'B', 'M'};
            std::memcpy(header + 2, &file_size, 4);
            const std::uint32_t data_offset = 54, info_size = 40;
            const std::int32_t bmp_width = std::int32_t(width), bmp_height = -std::int32_t(shown_height);
            const std::uint16_t planes = 1, bits = 32;
            std::memcpy(header + 10, &data_offset, 4);
            std::memcpy(header + 14, &info_size, 4);
            std::memcpy(header + 18, &bmp_width, 4);
            std::memcpy(header + 22, &bmp_height, 4);
            std::memcpy(header + 26, &planes, 2);
            std::memcpy(header + 28, &bits, 2);
            std::fwrite(header, 1, 54, f);
            std::fwrite(dump_mapped, 1, std::size_t(picture_bytes), f);
            std::fclose(f);
        }
    }
    p.width = width;
    p.height = shown_height;
    p.due_ns = due_ns;
    {
        std::lock_guard<std::mutex> hold(paced_lock_);
        ready_.push_back(slot);
    }
    paced_wake_.notify_all();
    return !closed_;
}

namespace {
/* Asleep until `when` to a tenth of a millisecond (a high-resolution
   waitable timer), sleep_until where there is none. */
void SleepUntil(std::chrono::steady_clock::time_point when) {
#ifdef _WIN32
    thread_local HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                                                       TIMER_ALL_ACCESS);
    const auto left = when - std::chrono::steady_clock::now();
    if (left <= std::chrono::steady_clock::duration::zero()) return;
    if (timer) {
        LARGE_INTEGER due;
        due.QuadPart = -std::max<long long>(1, std::chrono::duration_cast<std::chrono::nanoseconds>(left).count() / 100);
        if (SetWaitableTimerEx(timer, &due, 0, nullptr, nullptr, nullptr, 0)) {
            WaitForSingleObject(timer, INFINITE);
            return;
        }
    }
#endif
    std::this_thread::sleep_until(when);
}

/* Whether a deadline may be waited for by spinning its last stretch (a
   sleep's wake-up can be late by a little): only with cores to spare - more
   than three for the process. With fewer, a time-critical thread spinning
   takes a core the game's threads need, the game falls behind, and the
   timer, retrying the blank it has not taken, spins the more: on two cores
   the race lost a third of its blanks and stopped for seconds at a time.
   There the high-resolution timer's sleep is the whole wait.
   PS2HOST_SPIN=0 or 1 decides instead. Looked at again now and then (the
   process's cores can change). */
bool SpareCores() {
    static const char* forced = std::getenv("PS2HOST_SPIN");
    if (forced) return forced[0] == '1';
    static std::atomic<int> looks{0};
    static std::atomic<bool> spare{true};
    if (looks.fetch_add(1, std::memory_order_relaxed) % 64 == 0) {
        DWORD_PTR process = 0, system = 0;
        int cores = int(std::thread::hardware_concurrency());
        if (GetProcessAffinityMask(GetCurrentProcess(), &process, &system) && process) {
            cores = 0;
            for (DWORD_PTR m = process; m; m &= m - 1) ++cores;
        }
        spare.store(cores >= 4, std::memory_order_relaxed);
    }
    return spare.load(std::memory_order_relaxed);
}
}  // namespace

void VulkanDisplay::PresentLoop() {
    using Clock = std::chrono::steady_clock;
#ifdef _WIN32
    // Each picture shown at its time with every core busy: the highest priority
    // (asleep almost always).
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
#endif
    for (;;) {
        int slot;
        {
            std::unique_lock<std::mutex> hold(paced_lock_);
            paced_wake_.wait(hold, [&] { return stop_ || !ready_.empty(); });
            if (stop_) return;
            slot = ready_.front();
        }
        // The swapchain's next image, and the last present's command buffer
        // done, ahead of the picture's time: what may wait (the compositor
        // holding the images, a 144 Hz desktop's) waits now, not when it is
        // due - then only the copy and the present are left.
        std::unique_lock<std::mutex> presenting(present_lock_);
        std::uint32_t index = 0;
        bool ok = true;
        const bool began = BeginPresent(&index, &ok);
        // In order, each when it is due.
        const Clock::time_point due = std::min(Clock::time_point{std::chrono::nanoseconds(paced_[slot].due_ns)},
                                               Clock::now() + std::chrono::milliseconds(50));
        if (!SpareCores()) {
            SleepUntil(due);
        } else {
            if (Clock::now() + std::chrono::microseconds(1500) < due) SleepUntil(due - std::chrono::microseconds(700));
            while (Clock::now() < due) std::this_thread::yield();
        }
        {
            std::lock_guard<std::mutex> hold(paced_lock_);
            if (stop_) {
                if (began) HoldPresent(index);
                return;
            }
            // The oldest waiting now (a newer one may have taken its turn
            // meanwhile): into the image already taken.
            if (ready_.empty()) {
                if (began) HoldPresent(index);
                continue;
            }
            slot = ready_.front();
            ready_.pop_front();
            taken_ = slot;
        }
        {
            if (began) {
                FinishPresent(index, paced_[slot].image, paced_[slot].width, paced_[slot].height);
                Submit(index);
                PresentObserver observer;
                {
                    std::lock_guard<std::mutex> hold_paced(paced_lock_);
                    observer = observer_;
                }
                if (observer)
                    observer(paced_[slot].due_ns, std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                                   Clock::now().time_since_epoch()).count()), false);
            }
        }
        presenting.unlock();
        {
            std::lock_guard<std::mutex> hold(paced_lock_);
            taken_ = -1;
            // [ZeroLabs 2026-11-15] Kept for ShowAgain.
            last_shown_ = slot;
            direct_image_ = 0;
        }
        paced_wake_.notify_all();
    }
}

// [ZeroLabs 2026-11-15] The last picture queued again, due now: its slot
// still holds it (a slot is written again only for a new picture, and none
// comes while the game is held) and FinishPresent draws the overlay as it is
// now. Only when nothing waits or is being shown, so a new picture is never
// held back.
void VulkanDisplay::ShowAgain() {
    std::uint64_t direct = 0;
    int direct_layout = 0;
    std::uint32_t direct_width = 0, direct_height = 0;
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    const std::uint64_t now_ns = std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
    // [ZeroLabs 2026-11-15] Only when the overlay changed, or 250 ms after
    // the last time (a window change redrawn): at every call (~66 a second)
    // it outran a 60 Hz refresh and filled the swapchain's queue.
    std::uint64_t overlay_now = 0;
    {
        std::lock_guard<std::mutex> hold_overlay(overlay_lock_);
        overlay_now = overlay_generation_;
    }
    const bool overlay_changed = overlay_now != reshown_overlay_;
    const bool due_again = now_ns - reshown_ns_ >= 250'000'000ull;
    if (!overlay_changed && !due_again) return;
    {
        std::lock_guard<std::mutex> hold(paced_lock_);
        if (stop_ || taken_ >= 0 || !ready_.empty()) return;
        reshown_overlay_ = overlay_now;
        reshown_ns_ = now_ns;
        if (last_shown_ >= 0) {
            paced_[last_shown_].due_ns = now_ns;
            ready_.push_back(last_shown_);
        } else {
            direct = direct_image_;
            direct_layout = direct_layout_;
            direct_width = direct_width_;
            direct_height = direct_height_;
        }
    }
    // [ZeroLabs 2026-11-15] Frame pacing off: the last picture was the
    // renderer's own image, shown as it was. Copied once into a paced slot
    // (the game is held: the renderer draws nothing new into it meanwhile);
    // once that copy is shown, last_shown_ names it and the calls after
    // show it again as above.
    if (direct) {
        PresentImageAt(direct, direct_layout, direct_width, direct_height, now_ns);
        return;
    }
    paced_wake_.notify_all();
}

bool VulkanDisplay::Submit(std::uint32_t index) {
    vkEndCommandBuffer(cmd_);
    // The swapchain image, and (with a present queue of its own) all that
    // was handed to the renderer's queue before: the picture copied from it.
    const VkPipelineStageFlags wait_stages[2] = {VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT};
    VkSemaphore waits[2] = {acquired_, VK_NULL_HANDLE};
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.waitSemaphoreCount = 1;
    submit.pWaitSemaphores = waits;
    submit.pWaitDstStageMask = wait_stages;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd_;
    submit.signalSemaphoreCount = 1;
    submit.pSignalSemaphores = &rendered_[index];
    VkPresentInfoKHR present{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    present.waitSemaphoreCount = 1;
    present.pWaitSemaphores = &rendered_[index];
    present.swapchainCount = 1;
    present.pSwapchains = &swapchain_;
    present.pImageIndices = &index;
    VkResult r;
    {
        std::lock_guard<std::mutex> hold(g_queue_lock);
        waits[1] = Handoff();
        if (waits[1]) submit.waitSemaphoreCount = 2;
        if (!Check(vkQueueSubmit(present_queue_, 1, &submit, fence_), "vkQueueSubmit")) return false;
        r = vkQueuePresentKHR(present_queue_, &present);
    }
    {
        const auto now = std::chrono::steady_clock::now();
        std::lock_guard<std::mutex> hold(pacing_lock_);
        if (last_present_.time_since_epoch().count()) {
            const double ms = std::chrono::duration<double, std::milli>(now - last_present_).count();
            ++presents_;
            interval_sum_ += ms;
            interval_squares_ += ms * ms;
            interval_longest_ = std::max(interval_longest_, ms);
            static const bool hitch = std::getenv("PS2HOST_HITCH") != nullptr;
            if (hitch && ms > 25.0)
                std::fprintf(stderr, "[hitch] present: %.1f ms since the last\n", ms);
        }
        last_present_ = now;
        // The FPS counter's: presents counted over half a second at a time.
        if (r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR) ++fps_presents_;
        const double counted = std::chrono::duration<double>(now - fps_since_).count();
        if (counted >= 0.5) {
            fps_.store(fps_since_.time_since_epoch().count() ? fps_presents_ / counted : 0.0);
            fps_presents_ = 0;
            fps_since_ = now;
        }
    }
    if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR) stale_ = true;
    else if (!Check(r, "vkQueuePresentKHR")) return false;
    return true;
}

Display::Pacing VulkanDisplay::TakePacing() {
    std::lock_guard<std::mutex> hold(pacing_lock_);
    Pacing p;
    p.presents = presents_;
    if (presents_) {
        p.mean_ms = interval_sum_ / double(presents_);
        p.jitter_ms = std::sqrt(std::max(0.0, interval_squares_ / double(presents_) - p.mean_ms * p.mean_ms));
        p.longest_ms = interval_longest_;
    }
    presents_ = 0;
    interval_sum_ = interval_squares_ = interval_longest_ = 0;
    return p;
}

void VulkanDisplay::SetVsync(bool on) {
    if (vsync_ == on) return;
    vsync_ = on;
    stale_ = true;                              // the swapchain again, with the other mode
}

/* The display mode fullscreen takes: the desktop's resolution at a refresh
   that the game's ~60 frames a second divide evenly (120 Hz, else 60 Hz),
   not above the desktop's - null for the desktop's own (borderless), when it
   is such a rate already or the display offers none. On a 144 Hz display a
   frame took two refreshes, then three (14 and 21 ms): a judder no pacing
   undoes. */
const SDL_DisplayMode* EvenMode(SDL_Window* window) {
    const SDL_DisplayID id = SDL_GetDisplayForWindow(window);
    const SDL_DisplayMode* desktop = id ? SDL_GetDesktopDisplayMode(id) : nullptr;
    if (!desktop) return nullptr;
    auto even = [](float hz) {
        const int n = int(hz / 60.0f + 0.5f);
        return n >= 1 && std::fabs(hz - 60.0f * float(n)) < 0.6f * float(n);
    };
    if (even(desktop->refresh_rate)) return nullptr;
    int count = 0;
    SDL_DisplayMode** modes = SDL_GetFullscreenDisplayModes(id, &count);
    static SDL_DisplayMode chosen;
    const SDL_DisplayMode* best = nullptr;
    for (int i = 0; modes && i < count; ++i) {
        const SDL_DisplayMode* m = modes[i];
        if (m->w != desktop->w || m->h != desktop->h || !even(m->refresh_rate)) continue;
        if (m->refresh_rate > desktop->refresh_rate + 0.5f) continue;
        if (!best || m->refresh_rate > best->refresh_rate) best = m;
    }
    if (best) chosen = *best;
    SDL_free(modes);
    return best ? &chosen : nullptr;
}

void VulkanDisplay::SetFullscreen(bool on) {
    if (!window_) return;
    if (on) {
        const SDL_DisplayMode* mode = EvenMode(window_);
        SDL_SetWindowFullscreenMode(window_, mode);
        if (mode)
            std::fprintf(stderr, "[display] fullscreen at %dx%d, %.2f Hz\n", mode->w, mode->h,
                         double(mode->refresh_rate));
    }
    SDL_SetWindowFullscreen(window_, on);
    fullscreen_cursor_stale_ = true;        // the system's pointer: hidden in fullscreen (UpdateCursor)
    cursor_showing_ = -1;
    UpdateCursor();
    stale_ = true;
}

bool VulkanDisplay::Fullscreen() const {
    return window_ && (SDL_GetWindowFlags(window_) & SDL_WINDOW_FULLSCREEN) != 0;
}

bool VulkanDisplay::Pump() {
    {
        std::lock_guard<std::mutex> hold(title_lock_);
        if (title_changed_ && window_) SDL_SetWindowTitle(window_, title_.c_str());
        title_changed_ = false;
    }
    // Each controller's: the triggers' effects as last set, when they change
    // (off on one SetTriggerTargets leaves out), and the motors as the game
    // last set them - renewed before SDL's duration runs out, stopped when
    // set to zero.
    {
        TriggerEffect wanted[2];
        std::vector<std::uint32_t> targets;
        {
            std::lock_guard<std::mutex> hold(triggers_lock_);
            wanted[0] = triggers_[0];
            wanted[1] = triggers_[1];
            targets = trigger_targets_;
        }
        const std::uint64_t now = SDL_GetTicks();
        std::lock_guard<std::mutex> hold(pads_lock_);
        for (Gamepad& g : pads_) {
            const bool target = targets.empty() || std::find(targets.begin(), targets.end(), g.id) != targets.end();
            const TriggerEffect left = target ? wanted[0] : TriggerEffect{}, right = target ? wanted[1] : TriggerEffect{};
            if (g.triggers_unsent || !(left == g.triggers_sent[0]) || !(right == g.triggers_sent[1])) {
                SendTriggers(g.pad, left, right);
                g.triggers_sent[0] = left;
                g.triggers_sent[1] = right;
                g.triggers_unsent = false;
            }
            const std::uint32_t r = g.rumble;
            if (r != g.rumble_sent || (r && now - g.rumble_renewed > 200)) {
                SDL_RumbleGamepad(g.pad, std::uint16_t(r >> 16), std::uint16_t(r), r ? 400 : 0);
                g.rumble_sent = r;
                g.rumble_renewed = now;
            }
        }
    }
    // Mouse look (CaptureMouse): the pointer held and hidden while wanted and
    // the window has the focus.
    {
        const bool focused = (SDL_GetWindowFlags(window_) & SDL_WINDOW_INPUT_FOCUS) != 0;
        const bool capture = capture_wanted_.load() && focused;
        if (capture != capture_set_) {
            SDL_SetWindowRelativeMouseMode(window_, capture);
            // Held inside the window as well (the cursor clipped to it): a
            // remote desktop's pointer, which relative mode's re-centring
            // does not move, left the window at its edge otherwise.
            SDL_SetWindowMouseGrab(window_, capture);
            if (!capture) SDL_SetWindowMouseRect(window_, nullptr);
            capture_set_ = capture;
        }
        // The clip follows the window (moved, resized, fullscreen).
        if (capture_set_) {
            int x = 0, y = 0, w = 0, h = 0;
            SDL_GetWindowSize(window_, &w, &h);
            const SDL_Rect inside{x, y, w, h};
            SDL_SetWindowMouseRect(window_, &inside);
        }
    }
    SDL_Event e;
    while (SDL_PollEvent(&e)) {
        if (e.type == SDL_EVENT_QUIT || e.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED) closed_ = true;
        if (e.type == SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED) stale_ = true;
        if (e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat && e.key.scancode == SDL_SCANCODE_RETURN &&
            (e.key.mod & SDL_KMOD_ALT))
            SetFullscreen(!Fullscreen());
        // A capture: F12, or P (F12 does not reach the game over a remote desktop).
        if (e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat &&
            (e.key.scancode == SDL_SCANCODE_F12 || e.key.scancode == SDL_SCANCODE_P))
            capture_ = true;
        // [ZeroLabs 2026-11-15] Tab toggles the texture pack, not with Alt
        // held: switching windows (Alt+Tab) must not turn it off.
        if (e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat && e.key.scancode == SDL_SCANCODE_TAB &&
            !(e.key.mod & SDL_KMOD_ALT))
            texture_pack_ = true;
        if (e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat && e.key.scancode == SDL_SCANCODE_F1) fps_toggle_ = true;
        // [ZeroLabs 2026-11-15] L3 + R3 no longer starts a capture: it is the
        // PC settings panel's (pc_menu.cpp), and one press did both - a
        // capture of every pass held Dirge of Cerberus for minutes.
        if (e.type == SDL_EVENT_MOUSE_MOTION) {
            MouseAt(e.motion.x, e.motion.y);
            std::lock_guard<std::mutex> hold(mouse_lock_);
            mouse_.dx += e.motion.xrel;
            mouse_.dy += e.motion.yrel;
        }
        if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN || e.type == SDL_EVENT_MOUSE_BUTTON_UP) {
            MouseAt(e.button.x, e.button.y);
            const int bit = e.button.button == SDL_BUTTON_LEFT ? 0 : e.button.button == SDL_BUTTON_MIDDLE ? 1
                          : e.button.button == SDL_BUTTON_RIGHT ? 2 : -1;
            std::lock_guard<std::mutex> hold(mouse_lock_);
            if (bit >= 0 && e.button.down) {
                mouse_.held |= 1u << bit;
                mouse_.pressed |= 1u << bit;
            } else if (bit >= 0) {
                mouse_.held &= ~(1u << bit);
            }
        }
        if (e.type == SDL_EVENT_MOUSE_WHEEL) {
            std::lock_guard<std::mutex> hold(mouse_lock_);
            mouse_.wheel += e.wheel.direction == SDL_MOUSEWHEEL_FLIPPED ? -e.wheel.y : e.wheel.y;
        }
        if (e.type == SDL_EVENT_WINDOW_MOUSE_LEAVE) {
            std::lock_guard<std::mutex> hold(mouse_lock_);
            mouse_.over = false;
            mouse_.held = 0;
        }
        if (e.type == SDL_EVENT_WINDOW_FOCUS_LOST) {
            std::lock_guard<std::mutex> hold(mouse_lock_);
            mouse_.held = 0;
        }
        if (e.type == SDL_EVENT_GAMEPAD_ADDED) {
            std::lock_guard<std::mutex> hold(pads_lock_);
            if (!FindPad(e.gdevice.which)) {
                if (SDL_Gamepad* pad = SDL_OpenGamepad(e.gdevice.which)) {
                    Gamepad g;
                    g.pad = pad;
                    g.id = e.gdevice.which;
                    pads_.push_back(g);
                    // [ZeroLabs 2026-12-13] Its gyro, when it has one (a
                    // DualShock 4, DualSense, Switch Pro; no Xbox pad):
                    // SDL sends its readings as events from now on.
                    const bool gyro = SDL_GamepadHasSensor(pad, SDL_SENSOR_GYRO) &&
                                      SDL_SetGamepadSensorEnabled(pad, SDL_SENSOR_GYRO, true);
                    std::fprintf(stderr, "[window] controller %u: %s%s\n", unsigned(g.id), SDL_GetGamepadName(pad),
                                 gyro ? " (gyro)" : "");
                }
            }
        }
        // [ZeroLabs 2026-12-13] A gyro reading: its rate (radians a second)
        // times the time since that controller's last reading. The first
        // reading of a controller only starts its clock; a gap over 100 ms
        // (the sensor paused) counts as 100 ms at most.
        if (e.type == SDL_EVENT_GAMEPAD_SENSOR_UPDATE && e.gsensor.sensor == SDL_SENSOR_GYRO) {
            const std::uint64_t now_ns = e.gsensor.sensor_timestamp ? e.gsensor.sensor_timestamp : e.gsensor.timestamp;
            std::lock_guard<std::mutex> hold(gyro_lock_);
            gyro_seen_ = true;
            auto last = gyro_last_ns_.find(e.gsensor.which);
            if (last != gyro_last_ns_.end() && now_ns > last->second) {
                const double step = std::min(0.1, double(now_ns - last->second) / 1e9);
                for (int axis = 0; axis < 3; ++axis) gyro_turn_[axis] += float(e.gsensor.data[axis] * step);
            }
            gyro_last_ns_[e.gsensor.which] = now_ns;
        }
        if (e.type == SDL_EVENT_GAMEPAD_REMOVED) {
            std::lock_guard<std::mutex> hold(pads_lock_);
            for (auto g = pads_.begin(); g != pads_.end(); ++g)
                if (g->id == e.gdevice.which) {
                    std::fprintf(stderr, "[window] controller %u unplugged\n", unsigned(g->id));
                    SDL_CloseGamepad(g->pad);
                    pads_.erase(g);
                    break;
                }
        }
    }
    UpdateCursor();
    return !closed_;
}

/* The pointer at (x, y), in the window's own units (points): in pixels, then
   across the picture as shown. */
void VulkanDisplay::MouseAt(float x, float y) {
    const float density = window_ ? SDL_GetWindowPixelDensity(window_) : 1.0f;
    const float px = x * (density > 0.0f ? density : 1.0f), py = y * (density > 0.0f ? density : 1.0f);
    std::lock_guard<std::mutex> hold(mouse_lock_);
    if (px != mouse_px_ || py != mouse_py_ || !mouse_.over) mouse_.moved = true;
    mouse_px_ = px;
    mouse_py_ = py;
    mouse_.over = true;
    mouse_.x = (px - float(shown_x0_.load())) / float(shown_w_.load());
    mouse_.y = (py - float(shown_y0_.load())) / float(shown_h_.load());
}

/* The window's pointer: the game's, at a size that goes with the picture's
   (its art's height a twentieth of the picture's), while the game wants it;
   otherwise the system's - hidden in fullscreen. */
void VulkanDisplay::UpdateCursor() {
    if (!window_) return;
    const bool want = cursor_wanted_.load();
    std::uint32_t size = std::uint32_t(float(shown_h_.load()) / 20.0f + 0.5f);
    size = std::clamp<std::uint32_t>(size, 20, 128);
    if (want) {
        std::lock_guard<std::mutex> hold(mouse_lock_);
        if (!cursor_art_.empty() && (!cursor_ || cursor_size_ != size)) {
            // The art resampled to `size` (bilinear, by premultiplied colour).
            const std::uint32_t w = size, h = std::uint32_t(float(size) * float(cursor_height_) /
                                                            float(cursor_width_) + 0.5f);
            SDL_Surface* surface = SDL_CreateSurface(int(w), int(h), SDL_PIXELFORMAT_RGBA32);
            if (surface) {
                for (std::uint32_t y = 0; y < h; ++y) {
                    auto* row = reinterpret_cast<std::uint8_t*>(surface->pixels) + std::size_t(y) * surface->pitch;
                    for (std::uint32_t x = 0; x < w; ++x) {
                        const float sx = (float(x) + 0.5f) * float(cursor_width_) / float(w) - 0.5f;
                        const float sy = (float(y) + 0.5f) * float(cursor_height_) / float(h) - 0.5f;
                        const int x0 = int(std::floor(sx)), y0 = int(std::floor(sy));
                        const float fx = sx - float(x0), fy = sy - float(y0);
                        float sum[4] = {};
                        for (int k = 0; k < 4; ++k) {
                            const int ix = std::clamp(x0 + (k & 1), 0, int(cursor_width_) - 1);
                            const int iy = std::clamp(y0 + (k >> 1), 0, int(cursor_height_) - 1);
                            const float weight = ((k & 1) ? fx : 1.0f - fx) * ((k >> 1) ? fy : 1.0f - fy);
                            const std::uint32_t p = cursor_art_[std::size_t(iy) * cursor_width_ + ix];
                            const float a = float(p >> 24) / 255.0f;
                            sum[0] += weight * float(p & 0xFF) * a;
                            sum[1] += weight * float((p >> 8) & 0xFF) * a;
                            sum[2] += weight * float((p >> 16) & 0xFF) * a;
                            sum[3] += weight * a;
                        }
                        const float a = sum[3];
                        row[4 * x + 0] = std::uint8_t(a > 0.0f ? std::min(255.0f, sum[0] / a + 0.5f) : 0.0f);
                        row[4 * x + 1] = std::uint8_t(a > 0.0f ? std::min(255.0f, sum[1] / a + 0.5f) : 0.0f);
                        row[4 * x + 2] = std::uint8_t(a > 0.0f ? std::min(255.0f, sum[2] / a + 0.5f) : 0.0f);
                        row[4 * x + 3] = std::uint8_t(std::min(255.0f, a * 255.0f + 0.5f));
                    }
                }
                SDL_Cursor* made = SDL_CreateColorCursor(surface, int(float(cursor_hot_x_) * float(w) / float(cursor_width_)),
                                                         int(float(cursor_hot_y_) * float(h) / float(cursor_height_)));
                SDL_DestroySurface(surface);
                if (made) {
                    if (cursor_showing_ == 1) SDL_SetCursor(made);
                    if (cursor_) SDL_DestroyCursor(cursor_);
                    cursor_ = made;
                    cursor_size_ = size;
                    std::fprintf(stderr, "[display] the game's pointer at %ux%u\n", w, h);
                } else {
                    std::fprintf(stderr, "[display] the game's pointer: %s\n", SDL_GetError());
                }
            }
        }
    }
    const int showing = want && cursor_ ? 1 : 0;
    if (showing == cursor_showing_ && !(showing == 0 && fullscreen_cursor_stale_)) return;
    cursor_showing_ = showing;
    fullscreen_cursor_stale_ = false;
    if (showing) {
        SDL_SetCursor(cursor_);
        SDL_ShowCursor();
    } else {
        SDL_SetCursor(SDL_GetDefaultCursor());
        if (Fullscreen()) SDL_HideCursor();
        else SDL_ShowCursor();
    }
}

namespace {
std::uint8_t FamilyOf(SDL_Gamepad* pad) {
    switch (SDL_GetGamepadType(pad)) {
        case SDL_GAMEPAD_TYPE_PS3:
        case SDL_GAMEPAD_TYPE_PS4:
        case SDL_GAMEPAD_TYPE_PS5:
            return Display::kPlayStationController;
        case SDL_GAMEPAD_TYPE_XBOX360:
        case SDL_GAMEPAD_TYPE_XBOXONE:
            return Display::kXboxController;
        default:
            return Display::kOtherController;
    }
}

/* Where each DualShock 2 input comes from (SetPadMapping): the usual
   controller input, another button, a trigger, or nothing. */
struct PadSource {
    enum Kind : int { kUsual, kButton, kTrigger, kNothing };
    Kind kind = kUsual;
    int id = 0;                             // an SDL_GamepadButton or SDL_GamepadAxis
};
PadSource g_pad_sources[16];

/* The usual source of DualShock 2 input `input` (PadState's order): SDL's
   buttons by position - south is the DualShock's cross - and the triggers
   for L2 and R2. */
PadSource UsualSource(int input) {
    static const SDL_GamepadButton kButtons[16] = {
        SDL_GAMEPAD_BUTTON_BACK,      SDL_GAMEPAD_BUTTON_LEFT_STICK,    SDL_GAMEPAD_BUTTON_RIGHT_STICK,
        SDL_GAMEPAD_BUTTON_START,     SDL_GAMEPAD_BUTTON_DPAD_UP,       SDL_GAMEPAD_BUTTON_DPAD_RIGHT,
        SDL_GAMEPAD_BUTTON_DPAD_DOWN, SDL_GAMEPAD_BUTTON_DPAD_LEFT,     SDL_GAMEPAD_BUTTON_INVALID,
        SDL_GAMEPAD_BUTTON_INVALID,   SDL_GAMEPAD_BUTTON_LEFT_SHOULDER, SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER,
        SDL_GAMEPAD_BUTTON_NORTH,     SDL_GAMEPAD_BUTTON_EAST,          SDL_GAMEPAD_BUTTON_SOUTH,
        SDL_GAMEPAD_BUTTON_WEST};
    if (input == 8) return {PadSource::kTrigger, SDL_GAMEPAD_AXIS_LEFT_TRIGGER};
    if (input == 9) return {PadSource::kTrigger, SDL_GAMEPAD_AXIS_RIGHT_TRIGGER};
    return {PadSource::kButton, kButtons[input]};
}

/* Whether input `input` is held, and how far (0-255): a trigger past a
   quarter of its travel, a button all the way. */
bool Held(SDL_Gamepad* pad, int input, std::uint8_t* travel) {
    PadSource source = g_pad_sources[input];
    if (source.kind == PadSource::kUsual) source = UsualSource(input);
    *travel = 0;
    if (source.kind == PadSource::kButton) {
        const bool down = SDL_GetGamepadButton(pad, SDL_GamepadButton(source.id));
        *travel = down ? 255 : 0;
        return down;
    }
    if (source.kind == PadSource::kTrigger) {
        const int value = SDL_GetGamepadAxis(pad, SDL_GamepadAxis(source.id));
        *travel = std::uint8_t(std::clamp(value, 0, 32767) >> 7);
        return value > 8192;
    }
    return false;
}

/* One controller as a DualShock 2 reads. */
Display::PadState ReadPad(SDL_Gamepad* pad) {
    Display::PadState s;
    for (int input = 0; input < 16; ++input) {
        std::uint8_t travel = 0;
        if (Held(pad, input, &travel)) s.buttons |= std::uint16_t(1u << input);
        if (input == 8) s.l2 = travel;
        if (input == 9) s.r2 = travel;
    }
    // Sticks: -32768-32767 to 0-255, down and right the larger, as the
    // DualShock's; a small dead zone reads as centred.
    static const SDL_GamepadAxis kAxes[4] = {SDL_GAMEPAD_AXIS_RIGHTX, SDL_GAMEPAD_AXIS_RIGHTY,
                                             SDL_GAMEPAD_AXIS_LEFTX, SDL_GAMEPAD_AXIS_LEFTY};
    for (int i = 0; i < 4; ++i) {
        const int v = SDL_GetGamepadAxis(pad, kAxes[i]);
        s.sticks[i] = (v > -4096 && v < 4096) ? 0x80 : std::uint8_t((v + 32768) >> 8);
    }
    s.family = FamilyOf(pad);
    return s;
}
}  // namespace

void VulkanDisplay::SetPadMapping(const std::vector<std::string>& sources) {
    std::lock_guard<std::mutex> hold(pads_lock_);
    for (int input = 0; input < 16; ++input) {
        const std::string name = input < int(sources.size()) ? sources[input] : std::string();
        PadSource& source = g_pad_sources[input];
        source = PadSource{};
        if (name.empty()) continue;
        const SDL_GamepadButton button = SDL_GetGamepadButtonFromString(name.c_str());
        const SDL_GamepadAxis axis = SDL_GetGamepadAxisFromString(name.c_str());
        if (button != SDL_GAMEPAD_BUTTON_INVALID) {
            source = {PadSource::kButton, button};
        } else if (axis == SDL_GAMEPAD_AXIS_LEFT_TRIGGER || axis == SDL_GAMEPAD_AXIS_RIGHT_TRIGGER) {
            source = {PadSource::kTrigger, axis};
        } else {
            source = {PadSource::kNothing, 0};
        }
    }
}

bool VulkanDisplay::Pad(PadState* state) const {
    std::lock_guard<std::mutex> hold(pads_lock_);
    if (pads_.empty()) return false;
    *state = ReadPad(pads_.front().pad);
    return true;
}

bool VulkanDisplay::PadOf(std::uint32_t id, PadState* state) const {
    std::lock_guard<std::mutex> hold(pads_lock_);
    const Gamepad* g = FindPad(id);
    if (!g) return false;
    *state = ReadPad(g->pad);
    return true;
}

std::vector<Display::ControllerInfo> VulkanDisplay::Controllers() const {
    std::lock_guard<std::mutex> hold(pads_lock_);
    std::vector<ControllerInfo> list;
    for (const Gamepad& g : pads_) {
        const char* name = SDL_GetGamepadName(g.pad);
        list.push_back({g.id, name ? name : "Controller", FamilyOf(g.pad)});
    }
    return list;
}

/* A DualSense's effects packet (SDL's HIDAPI PS5 driver takes it as the
   controller's output report's effects part: SDL_SendGamepadEffect), the
   triggers' alone: their effects at 10 (right) and 21 (left), 11 bytes each,
   enabled by bits 2 and 3 of the first byte. An effect: its mode, then its
   parameters - 0x05 off; 0x01 resistance (start, force); 0x06 vibration
   (frequency, amplitude, start). */
void VulkanDisplay::SendTriggers(SDL_Gamepad* pad, const TriggerEffect& left, const TriggerEffect& right) {
    if (!pad || SDL_GetGamepadType(pad) != SDL_GAMEPAD_TYPE_PS5) return;
    std::uint8_t packet[47] = {};
    packet[0] = 0x04 | 0x08;
    auto put = [](std::uint8_t* at, const TriggerEffect& t) {
        switch (t.kind) {
            case TriggerEffect::kResistance:
                at[0] = 0x01, at[1] = t.start, at[2] = t.force;
                break;
            case TriggerEffect::kVibration:
                at[0] = 0x06, at[1] = t.frequency, at[2] = t.force, at[3] = t.start;
                break;
            default:
                at[0] = 0x05;
        }
    };
    put(packet + 10, right);
    put(packet + 21, left);
    if (!SDL_SendGamepadEffect(pad, packet, sizeof packet))
        std::fprintf(stderr, "[window] trigger effects: %s\n", SDL_GetError());
}

void VulkanDisplay::ReleaseController() {
    std::lock_guard<std::mutex> hold(pads_lock_);
    for (Gamepad& g : pads_) {
        SendTriggers(g.pad, TriggerEffect{}, TriggerEffect{});
        SDL_RumbleGamepad(g.pad, 0, 0, 0);
    }
}

bool VulkanDisplay::Focused() const {
    return window_ && (SDL_GetWindowFlags(window_) & SDL_WINDOW_INPUT_FOCUS) != 0;
}

bool VulkanDisplay::KeyDown(int scancode) const {
    int n = 0;
    const bool* keys = SDL_GetKeyboardState(&n);
    return keys && scancode >= 0 && scancode < n && keys[scancode];
}

VulkanDisplay::~VulkanDisplay() {
    {
        std::lock_guard<std::mutex> hold(paced_lock_);
        stop_ = true;
    }
    paced_wake_.notify_all();
    if (present_thread_.joinable()) present_thread_.join();
    shared_.reset();
    if (device_) vkDeviceWaitIdle(device_);
    DestroyPaced();
    if (copy_pool_) vkDestroyCommandPool(device_, copy_pool_, nullptr);
    DestroyPicture();
    DestroyPostImages();
    DestroySmaa();
    if (fxaa_pipeline_) vkDestroyPipeline(device_, fxaa_pipeline_, nullptr);
    if (downsample_pipeline_) vkDestroyPipeline(device_, downsample_pipeline_, nullptr);
    if (post_layout_) vkDestroyPipelineLayout(device_, post_layout_, nullptr);
    if (post_descriptors_) vkDestroyDescriptorPool(device_, post_descriptors_, nullptr);
    if (post_set_layout_) vkDestroyDescriptorSetLayout(device_, post_set_layout_, nullptr);
    if (post_sampler_) vkDestroySampler(device_, post_sampler_, nullptr);
    DestroyDeintImages();
    if (deint_.pipeline) vkDestroyPipeline(device_, deint_.pipeline, nullptr);
    if (deint_.layout) vkDestroyPipelineLayout(device_, deint_.layout, nullptr);
    if (deint_.descriptors) vkDestroyDescriptorPool(device_, deint_.descriptors, nullptr);
    if (deint_.set_layout) vkDestroyDescriptorSetLayout(device_, deint_.set_layout, nullptr);
    if (deint_.sampler) vkDestroySampler(device_, deint_.sampler, nullptr);
    DestroyCrtImages();
    if (crt_pipeline_) vkDestroyPipeline(device_, crt_pipeline_, nullptr);
    if (crt_layout_) vkDestroyPipelineLayout(device_, crt_layout_, nullptr);
    if (crt_descriptors_) vkDestroyDescriptorPool(device_, crt_descriptors_, nullptr);
    if (crt_set_layout_) vkDestroyDescriptorSetLayout(device_, crt_set_layout_, nullptr);
    if (crt_sampler_) vkDestroySampler(device_, crt_sampler_, nullptr);
    if (overlay_buffer_) vkDestroyBuffer(device_, overlay_buffer_, nullptr);
    if (overlay_memory_) vkFreeMemory(device_, overlay_memory_, nullptr);
    if (picture_overlay_buffer_) vkDestroyBuffer(device_, picture_overlay_buffer_, nullptr);
    if (picture_overlay_memory_) vkFreeMemory(device_, picture_overlay_memory_, nullptr);
    DestroySwapchain();
    if (device_) {
        for (int i = 0; i < kInFlight; ++i) {
            if (fences_[i]) vkDestroyFence(device_, fences_[i], nullptr);
            if (acquire_fences_[i]) vkDestroyFence(device_, acquire_fences_[i], nullptr);
            if (acquireds_[i]) vkDestroySemaphore(device_, acquireds_[i], nullptr);
            if (handoffs_[i]) vkDestroySemaphore(device_, handoffs_[i], nullptr);
        }
        if (pool_) vkDestroyCommandPool(device_, pool_, nullptr);
        vkDestroyDevice(device_, nullptr);
    }
    if (surface_) vkDestroySurfaceKHR(instance_, surface_, nullptr);
    if (instance_) vkDestroyInstance(instance_, nullptr);
    for (Gamepad& g : pads_) SDL_CloseGamepad(g.pad);
    if (window_) SDL_DestroyWindow(window_);
    SDL_Quit();
}

}  // namespace

std::unique_ptr<Display> CreateVulkanDisplay(const char* title, int width, int height, std::string* error) {
    auto display = std::make_unique<VulkanDisplay>();
    if (!display->Init(title, width, height)) {
        if (error) *error = display->error();
        return nullptr;
    }
    return display;
}

}  // namespace ps2gpu
