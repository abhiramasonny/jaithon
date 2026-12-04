// Print the 8-bit gray and alpha channels GraphicsMagick gives map_io for an image: "r g b gray alpha" per pixel.
#include <cstdint>
#include <cstdio>
#include <vector>
#include "Magick++.h"

int main(int argc, char ** argv)
{
  Magick::InitializeMagick(nullptr);
  Magick::Image img(argv[1]);
  size_t w = img.columns(), h = img.rows();
  std::vector<uint8_t> rgb(w * h * 3);
  std::vector<uint8_t> alphas(w * h);
  std::vector<uint8_t> grays(w * h);
  img.write(0, 0, w, h, "RGB", Magick::CharPixel, rgb.data());
  img.write(0, 0, w, h, "A", Magick::CharPixel, alphas.data());
  Magick::Image g = img;
  g.type(Magick::GrayscaleType);
  g.write(0, 0, w, h, "I", Magick::CharPixel, grays.data());
  for (size_t i = 0; i < w * h; i++) {
    printf("%d %d %d %d %d\n", rgb[3 * i], rgb[3 * i + 1], rgb[3 * i + 2], grays[i], alphas[i]);
  }
  return 0;
}
