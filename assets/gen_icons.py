"""Sinh monas.png + monas.ico từ design icon chuẩn: ô bo góc gradient xanh (#5aa9ff → #2f6bff)
cùng glyph M trắng của assets/icon-master.svg. Chạy: uv run python assets/gen_icons.py
"""
from PIL import Image, ImageDraw

# geometry đúng theo icon-master.svg (viewBox 1024, rx 245, glyph map 696.6..4790.4 → box 72.15,104.7,872.77)
RX = 245
S = 872.767801 / 4093.862291015625
OX, OY = 72.149433, 104.703674
VB = 696.5996044921875
GLYPH = [(700, 5230.40174269), (700, 700), (1750, 700), (2743.5, 2600), (3737, 700),
         (4787, 700), (4787, 5230.40174269), (3737, 5230.40174269), (3737, 2350),
         (3150, 3560), (2337, 3560), (1750, 2350), (1750, 5230.40174269)]
C1, C2 = (90, 169, 255), (47, 107, 255)  # #5aa9ff → #2f6bff


def render(size: int = 1024) -> Image.Image:
    ss = 4  # supersample rồi thu nhỏ → nét
    n = size * ss
    grad = Image.new("RGB", (257, 257))
    gp = grad.load()
    for y in range(257):
        for x in range(257):
            t = (x + y) / 512
            gp[x, y] = tuple(int(a + (b - a) * t) for a, b in zip(C1, C2))
    grad = grad.resize((n, n), Image.BICUBIC)

    mask = Image.new("L", (n, n), 0)
    d = ImageDraw.Draw(mask)
    d.rounded_rectangle([0, 0, n - 1, n - 1], radius=RX * ss, fill=255)

    glyph = Image.new("L", (n, n), 0)
    g = ImageDraw.Draw(glyph)
    pts = [((OX + (x - VB) * S) * ss, (OY + (y - VB) * S) * ss) for x, y in GLYPH]
    g.polygon(pts, fill=255)

    out = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    out.paste(grad, (0, 0), mask)
    out.paste((255, 255, 255, 255), (0, 0), glyph)  # glyph nằm trọn trong mask nên không tràn
    return out.resize((size, size), Image.LANCZOS)


if __name__ == "__main__":
    from pathlib import Path

    here = Path(__file__).parent
    big = render(1024)
    big.resize((512, 512), Image.LANCZOS).save(here / "monas.png")
    big.save(here / "monas.ico", format="ICO",
             sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print("đã ghi assets/monas.png (512) + assets/monas.ico (16..256)")
