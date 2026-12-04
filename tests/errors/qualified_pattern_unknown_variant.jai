# expect: E0410
import fixtures.qual_shapes as m

fn name_of(color: m.Color) -> str {
    return match color {
        m.Color.Red => "red"
        m.Color.Purple => "purple"
        _ => "other"
    }
}

print(name_of(m.Color.Red))
