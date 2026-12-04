# expect: E0502
import fixtures.qual_shapes as m

fn red_of(color: m.Color) -> int {
    return match color {
        m.Color.Rgb(r, g) => r + g
        _ => 0
    }
}

print(red_of(m.Color.Red))
