#: vsc category=data typed=yes
#: Dijkstra on a 700x700 grid (4-neighbour, cell-entry costs) with a hand-written binary heap of packed (dist, node) ints, from 24 sources.
const W: int = 700
const SOURCES: int = 24
const INF: int = 1 << 60

@compile
fn push(heap: list[int], size: int, key: int) -> int {
    var i: int = size
    heap[i] = key
    while i > 0 {
        let parent: int = (i - 1) >> 1
        if heap[parent] <= heap[i] { break }
        let t: int = heap[parent]
        heap[parent] = heap[i]
        heap[i] = t
        i = parent
    }
    return size + 1
}

@compile
fn pop(heap: list[int], size: int) -> int {
    let last: int = size - 1
    heap[0] = heap[last]
    var i: int = 0
    while true {
        let l: int = 2 * i + 1
        if l >= last { break }
        var c: int = l
        if l + 1 < last and heap[l + 1] < heap[l] { c = l + 1 }
        if heap[i] <= heap[c] { break }
        let t: int = heap[c]
        heap[c] = heap[i]
        heap[i] = t
        i = c
    }
    return last
}

@compile
fn dijkstra(cost: list[int], dist: list[int], heap: list[int], n: int, w: int, src: int) -> int {
    for i in 0..n { dist[i] = INF }
    dist[src] = 0
    var size: int = push(heap, 0, src)
    var settled: int = 0
    while size > 0 {
        let top: int = heap[0]
        size = pop(heap, size)
        let u: int = top & 0xFFFFF
        let d: int = top >> 20
        if d > dist[u] { continue }
        settled += 1
        let x: int = u % w
        if x > 0 {
            let nd: int = d + cost[u - 1]
            if nd < dist[u - 1] {
                dist[u - 1] = nd
                size = push(heap, size, (nd << 20) | (u - 1))
            }
        }
        if x < w - 1 {
            let nd: int = d + cost[u + 1]
            if nd < dist[u + 1] {
                dist[u + 1] = nd
                size = push(heap, size, (nd << 20) | (u + 1))
            }
        }
        if u >= w {
            let nd: int = d + cost[u - w]
            if nd < dist[u - w] {
                dist[u - w] = nd
                size = push(heap, size, (nd << 20) | (u - w))
            }
        }
        if u + w < n {
            let nd: int = d + cost[u + w]
            if nd < dist[u + w] {
                dist[u + w] = nd
                size = push(heap, size, (nd << 20) | (u + w))
            }
        }
    }
    return settled
}

@compile
fn main() -> int {
    let n: int = W * W
    var cost: list[int] = [0] * n
    var dist: list[int] = [0] * n
    var heap: list[int] = [0] * (4 * n + 8)
    for i in 0..n { cost[i] = 1 + (((i * 2654435761) >> 7) % 9) }
    var total: int = 0
    var far: int = 0
    var settled: int = 0
    for s in 0..SOURCES {
        settled += dijkstra(cost, dist, heap, n, W, (s * 104729) % n)
        for i in 0..n {
            total += dist[i]
            if dist[i] > far { far = dist[i] }
        }
    }
    print(settled)
    print(total)
    print(far)
    return 0
}
