import sibling_helper
from std.test import assert_eq

fn test_the_other_directory_gets_its_own_helper() { assert_eq(sibling_helper.origin(), "b") }
