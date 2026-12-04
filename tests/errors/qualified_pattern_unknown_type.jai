# expect: E0402
import fixtures.qual_shapes as m

fn name_of(color: any) -> str {
    return match color {
        m.Missing.Red => "red"
        _ => "other"
    }
}

print(name_of(m.Color.Red))
