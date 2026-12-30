# The border of texels with one and two channels, without a filter

The [texture test](../texture/README.md) has a digest from a GB10 (`sm_121a`, CUDA 13.5) for each of its cases. In 377 of them the filter mode is point, the texels have
one channel (195 cases) or two (182), and at least one axis has `cudaAddressModeBorder`: 384 reads each, 15 functions, all twelve kinds of texels, lines, planes, volumes
and layers, normalized or not, with and without mipmaps. In every case 115 reads or more give the border color. There is no new capture.

What an installed and moved emulator had of this:

| Fixture | What it reads | What was missing |
|---|---|---|
| `texture_modes_installed` | 147 of the 377 cases | It calls `emu::read_texture`, not CUDA's own functions, and has no edge control |
| `texture_filter_installed` | One and two channels with a border, through resource views | A texture without a view, and an edge control |
| All others | Clamp only, or four channels, or a filter | The case itself |

Here the installed emulator gives the digests of all 377 through `tex1D`, `tex2D`, `tex3D`, their layered, `Lod` and `Grad` forms, and those that tell whether a texel is resident.

[check.py](check.py) also wants two wrong textures to be noticed:

| Wrong | Cases that change |
|---|---|
| Clamp for border: the texel at the edge | all 377 |
| The first two lanes of the border color swapped | 255. In the other 122 both lanes have the same bits in the texel's format |

A read counts as one of the border if it stays when every texel changes, and changes when the border color does: 58,879 reads. In 39,522 of them the swap shows, also with
one channel, whose border is the first lane. The words of each case lie between two guards of 1,024 words, which must stay as they were. [installed.py](installed.py) does the same with the moved package.
