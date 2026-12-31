# A linear filter in one layer, on smaller mipmap levels

The [texture test](../texture/README.md) has a digest from a GB10 (`sm_121a`, CUDA 13.5) for each of its cases. In 20 of them `tex2DLayeredLod` or `tex2DLayeredGrad` reads two to six layers
with a linear filter between texels and none between mipmap levels: 384 reads each, of two to six levels, with one channel (7 cases), two (6) and four (7), of FP32, FP16, and 8 and 16 bits as
fractions. There is no new capture.

4,783 of these reads blend texels of a smaller level. 4,184 of them take the first or last row of their layer, where a wrong step would reach the layer before or after it. Layers have texels of
their own, so 1,841 differ on the next layer. The others ask for the last layer or one that is not there, which is the last again, or have the same result there.

An installed and moved emulator gave seven of these digests before, in `texture_modes_installed`, through `emu::read_texture` and not CUDA's own functions, and without the wrong reads below.
Here it gives all 20.

[check.py](check.py) also wants that

- no read changes if the texels of all layers but its own do, on all levels;
- no filter, the next layer and a level less each change all 20 cases, and a level more 14. The other six are at their last level already.

The words of each case lie between two guards of 1,024 words, which must stay as they were. [installed.py](installed.py) does the same with an emulator that is installed and moved.
