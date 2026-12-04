#: vsc category=dynamic typed=dyn
#: Closures and higher-order functions: map/filter/reduce chains over 1M ints, plus calls through composed closure factories.
const N: int = 1000000
const REPS: int = 80
const CALLS: int = 16000000
const MOD: int = 1000000007

fn make_adder(k) {
    return |x| x + k
}

fn make_scaler(k) {
    return |x| x * k % MOD
}

fn compose(f, g) {
    return |x| g(f(x))
}

fn main() -> int {
    let xs = [i * 7 % 1000 for i in 0..N]
    var acc = 0
    for r in 0..REPS {
        let bias = r
        acc = (acc + xs.map(|x| x * 3 + bias).filter(|x| x % 2 == 0).map(|x| x // 2).reduce(0, |a, b| (a + b) % MOD)) %
            MOD
    }
    let h = compose(make_adder(3), compose(make_scaler(5), make_adder(11)))
    var t = 0
    for i in 0..CALLS { t = (t + h(i)) % MOD }
    var counter = 0
    let bump = fn() -> int {
        counter += 1
        return counter
    }
    for _i in 0..1000000 { bump() }
    print(acc)
    print(t)
    print(counter)
    return 0
}
