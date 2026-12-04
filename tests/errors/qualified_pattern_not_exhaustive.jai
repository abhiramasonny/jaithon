# expect: E0501
import fixtures.qual_shapes as m

fn name_of(color: m.Color) -> str {
    return match color {
        m.Color.Red => "red"
    }
}

print(name_of(m.Color.Red))
