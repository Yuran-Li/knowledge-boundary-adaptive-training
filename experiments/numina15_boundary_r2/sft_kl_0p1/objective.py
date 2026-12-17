"""Forward KL on the native SFT trainer's shifted, supervised token positions."""
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def chunk_sums(student, reference, labels):
    log_student = F.log_softmax(student.float(), dim=-1)
    with torch.no_grad():
        log_reference = F.log_softmax(reference.float(), dim=-1)
    ce = F.nll_loss(log_student, labels, reduction="sum")
    kl = (log_reference.exp() * (log_reference - log_student)).sum()
    return ce, kl


def losses(student, reference, ids, mask):
    supervised = mask[:, 1:].bool()
    targets = ids[:, 1:][supervised]
    student = student[:, :-1, :][supervised]
    reference = reference.detach()[:, :-1, :][supervised]
    assert targets.numel() > 0
    # Split only across positions. Every softmax includes the entire vocabulary.
    ce = kl = student.new_zeros((), dtype=torch.float32)
    for s, r, y in zip(student.split(64), reference.split(64), targets.split(64), strict=True):
        if torch.is_grad_enabled() and s.requires_grad:
            c, k = checkpoint(chunk_sums, s, r, y, use_reentrant=False, preserve_rng_state=False)
        else:
            c, k = chunk_sums(s, r, y)
        ce, kl = ce + c, kl + k
    return ce / targets.numel(), kl / targets.numel()


def validate():
    torch.manual_seed(42)
    ids = torch.tensor([[1, 3, 2, 0, 1], [2, 1, 3, 2, 0]])
    mask = torch.tensor([[0, 0, 1, 1, 0], [0, 1, 1, 0, 0]])
    student = (torch.randn(2, 5, 4) * 2).requires_grad_()
    reference = torch.randn_like(student).requires_grad_()
    ce, kl = losses(student, reference, ids, mask)
    oracle = torch.nn.CrossEntropyLoss(reduction="none")(student[:, :-1].reshape(-1, 4), ids[:, 1:].reshape(-1))
    native = (oracle * mask[:, 1:].flatten()).sum() / mask[:, 1:].sum()
    active = [(0, 1), (0, 2), (1, 0), (1, 1)]
    p, q = reference.double().softmax(-1), student.double().softmax(-1)
    forward = sum((p[i,j]*(p[i,j].log()-q[i,j].log())).sum() for i,j in active)/4
    reverse = sum((q[i,j]*(q[i,j].log()-p[i,j].log())).sum() for i,j in active)/4
    torch.testing.assert_close(kl.double(), forward, rtol=1e-6, atol=1e-6)
    assert abs(float((kl-reverse).detach())) > .01
    torch.testing.assert_close(ce + 0*kl, native)
    native_grad = torch.autograd.grad(native, student)[0]
    zero_grad = torch.autograd.grad(ce+0*kl, student, retain_graph=True)[0]
    torch.testing.assert_close(zero_grad, native_grad)
    student_grad, ref_grad = torch.autograd.grad(kl, (student, reference), allow_unused=True)
    expected = torch.zeros_like(student)
    for i, j in active:
        expected[i,j] = (q[i,j] - p[i,j]).detach().float()/4
    torch.testing.assert_close(student_grad, expected)
    assert ref_grad is None and student_grad.norm() > 0
    return dict(forward_kl=kl.item(), reverse_control=reverse.item(), native_ce=native.item(),
                zero_lambda_ce=ce.item(), kl_student_grad_norm=student_grad.norm().item(),
                largest_zero_lambda_grad_difference=(zero_grad-native_grad).abs().max().item(),
                supervised_positions=len(active), reference_gradient=False)


if __name__ == "__main__":
    import json
    print(json.dumps(validate(), indent=2))
