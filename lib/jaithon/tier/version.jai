#: Versioning for the typed tier: a function with entry guards gets a strict twin that the
#: entry stub runs when a guard fails, so speculation never drops a call to the interpreter.
from .ir import Func, Val, Block, O_UCHK, S_FALLBACK

#: A deep copy of `f` before optimization; passes may then change either one alone.
pub fn clone_func(f: Func) -> Func {
    let g = Func(f.name)
    for v in f.vals {
        let w = Val(v.id, v.op, v.ty, v.args.copy(), v.imm, v.fimm, v.block)
        w.flush = v.flush.copy()
        w.elem = v.elem
        g.vals.push(w)
    }
    for b in f.blocks {
        let c = Block(b.id)
        c.params = b.params.copy()
        c.insts = b.insts.copy()
        c.kind = b.kind
        c.cond = b.cond
        c.succ = b.succ.copy()
        var sa: list[list[int]] = []
        for args in b.succ_args { sa.push(args.copy()) }
        c.succ_args = sa
        c.rets = b.rets.copy()
        c.preds = b.preds.copy()
        c.dead = b.dead
        c.hint = b.hint
        g.blocks.push(c)
    }
    g.sig = f.sig
    g.rets = f.rets.copy()
    g.ci_cache = f.ci_cache.copy()
    g.cb_cache = f.cb_cache.copy()
    g.cf_cache = f.cf_cache.copy()
    g.cf32_cache = f.cf32_cache.copy()
    g.f32s = f.f32s.copy()
    g.objs = f.objs.copy()
    g.kernel = f.kernel
    g.calls = f.calls
    g.written = f.written.copy()
    g.strict = f.strict
    return g
}

#: True when `f` has an entry guard that sends the call elsewhere.
pub fn has_fallback(f: Func) -> bool {
    for b in f.blocks {
        if b.dead { continue }
        for i in b.insts {
            let v = f.vals[i]
            if v.op == O_UCHK and v.imm == S_FALLBACK { return true }
        }
    }
    return false
}
