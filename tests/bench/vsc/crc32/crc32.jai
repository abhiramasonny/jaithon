#: vsc category=integer typed=yes
#: Table-driven CRC32 (reflected, 0xEDB88320) over a 1 MB generated buffer, run repeatedly with the crc carried through.
const SIZE: int = 1048576
const REPS: int = 100

@compile
fn make_table(table: list[int]) -> void {
    for n in 0..256 {
        var c: int = n
        for _k in 0..8 {
            if c & 1 != 0 {
                c = 0xEDB88320 ^ (c >> 1)
            } else {
                c = c >> 1
            }
        }
        table[n] = c
    }
}

@compile
fn fill(buf: list[int], n: int) -> void {
    var s: int = 42
    for i in 0..n {
        s = s *% 6364136223846793005 +% 1442695040888963407
        buf[i] = (s >> 40) & 255
    }
}

@compile
fn crc(table: list[int], buf: list[int], n: int, reps: int) -> int {
    var c: int = 0xFFFFFFFF
    for _r in 0..reps {
        for i in 0..n { c = table[(c ^ buf[i]) & 255] ^ (c >> 8) }
    }
    return c ^ 0xFFFFFFFF
}

fn main() -> int {
    var table: list[int] = [0] * 256
    var buf: list[int] = [0] * SIZE
    make_table(table)
    fill(buf, SIZE)
    print(crc(table, buf, SIZE, REPS))
    return 0
}
