"""Apply Landlock and deny outbound network syscalls before running CPU-only tests."""
import ctypes as c,os,sys,errno
from pathlib import Path
def restrict(root,here,scratch,extra=(),readonly=False):
    lib=c.CDLL(None,use_errno=True)
    def ok(n):
        if n<0:raise OSError(c.get_errno(),os.strerror(c.get_errno()))
        return n
    abi=ok(lib.syscall(444,0,0,1))
    mask=(1<<(13+int(abi>=2)+int(abi>=3)))-1
    fd=ok(lib.syscall(444,c.byref(c.c_uint64(mask)),8,0))
    class Rule(c.Structure):
        _pack_=1
        _fields_=[('access',c.c_uint64),('parent',c.c_int32)]
    def allow(p,bits):
        f=os.open(p,os.O_PATH|os.O_CLOEXEC)
        try:ok(lib.syscall(445,fd,1,c.byref(Rule(bits,f)),0))
        finally:os.close(f)
    for p in ('/usr',here,root/'runtime',root/'repo/kbat'):allow(p,13)
    for p in ('/etc','/proc','/sys',root/'releases/qwen'):allow(p,12)
    for path in extra:allow(path,12)
    allow(root,8)
    allow(root/'.kbat-stage0b',4)
    allow('/tmp',8)
    for f in ('/dev/null','/dev/zero','/dev/random','/dev/urandom'):allow(f,6 if f=='/dev/null' else 4)
    allow(root/'stage0c',12 if readonly else mask)
    allow(scratch,mask)
    sec=c.CDLL('libseccomp.so.2')
    sec.seccomp_init.restype=c.c_void_p
    ctx=c.c_void_p(sec.seccomp_init(0x7fff0000))
    assert ctx.value
    for name in (b'connect',b'sendto',b'sendmsg',b'sendmmsg'):
        nr=sec.seccomp_syscall_resolve_name(name)
        assert nr>=0 and sec.seccomp_rule_add(ctx,0x50000|errno.EPERM,nr,0)==0
    ok(lib.prctl(38,1,0,0,0));ok(lib.syscall(446,fd,0));os.close(fd)
    assert sec.seccomp_load(ctx)==0
    sec.seccomp_release(ctx)
    return abi
