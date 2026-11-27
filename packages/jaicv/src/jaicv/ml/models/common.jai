from ...core.mat import Mat
from ...core.types import CV_32F, CV_MAKETYPE

pub fn rows_of(data: Mat) -> list[list[float]] {
    data.flush()
    let values = data.to_list()
    let width = data.cols * data.channels()
    var out: list[list[float]] = []
    for row in 0..data.rows {
        var line: list[float] = []
        for column in 0..width { line.push(values[row * width + column]) }
        out.push(line)
    }
    return out
}

pub fn column_of(data: Mat) -> list[float] {
    data.flush()
    return data.to_list()
}

pub fn column_mat(values: list[float]) -> Mat {
    return Mat.from_list(values.len(), 1, CV_MAKETYPE(CV_32F, 1), values)
}
