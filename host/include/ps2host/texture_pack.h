#pragma once
/* Texture packs: PCSX2's texture replacements, used as PCSX2 uses them.

   A pack is a folder of .dds and .png files - in folders of their own if it
   likes; only a file's name counts - each named for the texture it replaces
   as PCSX2 names it (GSTextureReplacements.cpp): XXH3 hashes of the texture's
   GS memory and of its CLUT, its region, and its format and size -

     <texture>-<bits>.dds              <texture>-<clut>-<bits>.dds
     <texture>-r<w>x<h>-<bits>.dds     <texture>-<clut>-r<w>x<h>-<bits>.dds

   hashes in hex, bits PSM | TW << 6 | TH << 10 (TCC at bit 14, ignored) |
   TEXA's TA0 << 15, AEM << 23, TA1 << 24 for 24- and 16-bit formats. The
   hash covers what PCSX2's HashTextureLevel does: a texture's blocks as GS
   memory holds them, or its texels expanded (16- and 24-bit formats, a
   region, one smaller than a block) - so a pack made for PCSX2 replaces the
   same textures here.

   Files are read in the background, the first time their texture is drawn:
   the texture as the game has it until then (a frame or two). */

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ps2host/gs.h"

namespace ps2host {
namespace texture_pack {

/* A replacement as the renderer takes it (GsRenderer::UploadReplacement),
   under its file's `id`: RGBA8 (format 0; alpha as the GS's, 0x80 is 1.0, as
   PCSX2's packs have it) or BC1, BC2, BC3, BC7 (1-4) as the DDS stores them;
   `levels` largest first, one after another in `data`. A PNG's levels below
   the first are made here; a DDS has the ones it has (as PCSX2). */
struct Image {
    std::uint64_t id = 0;
    std::uint32_t format = 0, width = 0, height = 0, levels = 1;
    std::vector<std::uint8_t> data;
};
enum Format : std::uint32_t { kRgba8 = 0, kBc1 = 1, kBc2 = 2, kBc3 = 3, kBc7 = 4 };

/* Whether the GPU takes block-compressed images; if not, DDS files are
   decoded to RGBA8 as they are read. */
void SetBlockCompression(bool on);

/* Which texture: PCSX2's TextureName, as its file names spell it. */
struct Name {
    std::uint64_t texture = 0, clut = 0;
    std::uint32_t region_w = 0, region_h = 0;
    std::uint32_t bits = 0;
    bool operator==(const Name& o) const {
        return texture == o.texture && clut == o.clut && region_w == o.region_w && region_h == o.region_h &&
               bits == o.bits;
    }
    std::string Text() const;           // as a file is named, without its extension
};

/* The pack in `directory` (and its folders): the files it has, by name. The
   number of them; 0 for none or no such folder. */
std::size_t Open(const std::string& directory);
std::size_t Count();

/* Whether replacements are drawn (Tab, the "texture_pack" setting). Each
   change bumps Generation: textures the game has already drawn come back as
   it has them, or replaced. */
bool Enabled();
void SetEnabled(bool on);
std::uint64_t Generation();

/* PCSX2's name for the texture TEX0 describes, CLAMP's region of it, with
   TEXA, from `memory` - and `clut`, the GS model's 256 entries (Gs::Clut). */
Name NameOf(const gs::Memory& memory, std::uint64_t tex0, std::uint64_t clamp, std::uint64_t texa,
            const std::uint32_t* clut);

/* The replacement for `name`: an override's, or the pack's (when it is on);
   null if there is none - or while its file is still being read (asked for
   here: `*pending` says so; a later call has it). */
std::shared_ptr<const Image> Find(const Name& name, bool* pending);

/* A game's own replacements (overrides), beside any pack and drawn whether
   the pack is on or not: the PNG `png` (alpha as the GS's, 0x80 opaque) for
   the texture `name` names - spelt as a pack file's name, without its
   extension; null clears that one. A PNG passed again (the same pointer) is
   not decoded again. False for a name or PNG that cannot be read. Each
   change bumps Generation. */
bool SetOverride(const std::string& name, const std::uint8_t* png, std::size_t bytes);
/* An override a game draws itself: its pixels (RGBA8 as a PNG's, rows top
   down, alpha as the GS's) as an image, its smaller levels made - kept to
   use (SetOverride below) as often as the game likes, no work again. */
std::shared_ptr<const Image> MakeImage(std::vector<std::uint32_t> rgba, std::uint32_t width, std::uint32_t height);
/* That image for the texture `name` names (as SetOverride's PNG); null
   clears it. False for a name that cannot be read. */
bool SetOverride(const std::string& name, std::shared_ptr<const Image> image);
void ClearOverrides();

/* [ZeroLabs 2026-11-16] A game's replacement pinned to a texture's place:
   TEX0's TBP0, TBW, PSM, TW and TH, and the CLUT the draw reads (`clut`: 256
   entries as Gs::Clut has them; CSA picks a 4-bit texture's 16) - drawn in
   place of what memory holds there, whatever that is, the pack on or not.
   For a texture whose name cannot be computed from memory: Dirge of
   Cerberus' font atlas says 512 rows, and its last 64 are the screen the
   GPU draws. The game makes sure the texture is still there (and clears the
   pin, a null `image`, when it is not). Each change bumps Generation. */
void SetPinned(std::uint64_t tex0, const std::uint32_t* clut, std::shared_ptr<const Image> image);
bool AnyPinned();

/* [ZeroLabs 2026-11-16] A game's replacements made on demand: `generator`
   is called on the GS thread for each texture of one of `bits` (PSM | TW <<
   6 | TH << 10) decoded from memory with no replacement - its name, TEX0
   and the GS's CLUT (256 entries, as NameOf takes them) - once for each
   new content. It must return at once: it reads what it needs, makes the
   image elsewhere, and gives it with SetOverride(name) (which brings the
   texture back, replaced). Null turns it off. Dirge of Cerberus: its HUD's
   art, made 4x larger with smooth edges. */
using Generator = void (*)(const Name& name, std::uint64_t tex0, const std::uint32_t* clut);
void SetGenerator(Generator generator, const std::vector<std::uint32_t>& bits);
/* The bridge's call: the generator's, if it wants a texture of these bits. */
void Generate(const Name& name, std::uint64_t tex0, const std::uint32_t* clut);

/* [ZeroLabs 2026-11-16] Textures whose CPU copy of memory is current though
   the GPU holds their blocks newer (the game uploads them itself, over
   blocks the GPU drew into before): `trust` says which, by TEX0 (called on
   the GS thread; it must be quick). Those are named from the CPU's copy
   and their CLUT read from memory (CT32, CSM1), so a replacement - an
   override, a pack's, the generator's - can be used for them. Null: none. */
using Trust = bool (*)(std::uint64_t tex0);
void SetTrust(Trust trust);
bool Trusted(std::uint64_t tex0);
std::shared_ptr<const Image> FindPinned(std::uint64_t tex0, const std::uint32_t* clut);

/* Whether anything could be replaced: overrides, or a pack that is on. */
bool Active();
/* Whether a texture of these bits (PSM | TW << 6 | TH << 10) could be: the
   cheap test before NameOf's hashing. */
bool Wanted(std::uint32_t bits);

}  // namespace texture_pack
}  // namespace ps2host
