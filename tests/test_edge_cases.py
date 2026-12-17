# Copyright 2025 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Edge-case and regression tests for tesseract-torch.

Covers reported issues and scenarios that early testers are likely to encounter.
"""

import numpy as np
import pytest
import torch
import torch.autograd.forward_ad as fwAD

from tesseract_torch import apply_tesseract

# ---------------------------------------------------------------------------
# Issue 1: Tesseract.apply (from tesseract_core) with torch tensors
# ---------------------------------------------------------------------------


class TestTesseractCoreApplyWithTorchTensors:
    """Tesseract.apply (the raw Core API) doesn't handle torch tensors well.

    Known tesseract_core bugs:
    - HTTP client: ``_encode_array`` does ``arr.dtype.name`` which raises
      ``AttributeError: 'torch.dtype' object has no attribute 'name'`` for
      *any* torch tensor (torch.dtype != numpy.dtype).
    - Local client: ``np.asarray()`` during Pydantic validation raises
      ``RuntimeError: Can't call numpy() on Tensor that requires grad`` when
      the tensor tracks gradients.

    These tests document the local-client failure mode (HTTP variant needs a
    running container so is not tested here) and verify that
    ``apply_tesseract`` works around both issues.
    """

    def test_torch_dtype_has_no_name_attribute(self):
        """torch.dtype lacks the .name attr that numpy.dtype has (root cause of HTTP crash)."""
        assert not hasattr(torch.tensor(1.0).dtype, "name")
        assert hasattr(np.dtype(np.float32), "name")

    def test_apply_with_plain_torch_tensors_local(self, vectoradd_tess):
        """Raw Tesseract.apply with local client happens to work for plain tensors."""
        a = torch.tensor([1.0, 2.0, 3.0])
        b = torch.tensor([4.0, 5.0, 6.0])
        result = vectoradd_tess.apply({"a": a, "b": b})
        np.testing.assert_allclose(result["c"], [5.0, 7.0, 9.0])

    def test_apply_with_requires_grad_tensors_fails(self, vectoradd_tess):
        """Raw Tesseract.apply crashes with requires_grad tensors (known Core bug)."""
        a = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        b = torch.tensor([4.0, 5.0, 6.0])
        with pytest.raises(RuntimeError, match="requires grad"):
            vectoradd_tess.apply({"a": a, "b": b})

    def test_apply_tesseract_handles_all_torch_tensors(self, vectoradd_tess):
        """apply_tesseract (the wrapper) converts tensors before they reach Core."""
        a = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        b = torch.tensor([4.0, 5.0, 6.0])
        result = apply_tesseract(vectoradd_tess, {"a": a, "b": b})
        assert torch.allclose(result["c"], torch.tensor([5.0, 7.0, 9.0]))


# ---------------------------------------------------------------------------
# Issue 2: torch.func.vjp crashes with "Tensor that doesn't have storage"
# ---------------------------------------------------------------------------


class TestTorchFuncTransformsRejected:
    """torch.func transforms are not supported and should raise clearly."""

    def test_torch_func_vjp_raises(self, vectoradd_tess):
        params = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
        b = np.array([4.0, 5.0, 6.0], dtype=np.float32)

        with pytest.raises(RuntimeError, match=r"does not support torch\.func"):
            torch.func.vjp(
                lambda p: apply_tesseract(vectoradd_tess, {"a": p, "b": b})["c"],
                params,
            )

    def test_torch_func_jvp_raises(self, vectoradd_tess):
        params = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
        tangent = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32)
        b = np.array([4.0, 5.0, 6.0], dtype=np.float32)

        with pytest.raises(RuntimeError, match=r"does not support torch\.func"):
            torch.func.jvp(
                lambda p: apply_tesseract(vectoradd_tess, {"a": p, "b": b})["c"],
                (params,),
                (tangent,),
            )

    def test_torch_func_grad_raises(self, vectoradd_tess):
        params = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
        b = np.array([4.0, 5.0, 6.0], dtype=np.float32)

        with pytest.raises(RuntimeError, match=r"does not support torch\.func"):
            torch.func.grad(
                lambda p: apply_tesseract(vectoradd_tess, {"a": p, "b": b})["c"].sum()
            )(params)

    def test_batched_backward_raises(self, nonlinear_tess):
        """Batched cotangents have no storage either, and get the same error."""
        a = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
        b = torch.tensor([0.5, -1.0, 2.0], dtype=torch.float64)

        with pytest.raises(RuntimeError, match=r"does not support torch\.func"):
            torch.autograd.functional.jacobian(
                lambda a_: apply_tesseract(nonlinear_tess, {"a": a_, "b": b})["y"],
                a,
                vectorize=True,
            )

    def test_error_message_suggests_alternatives(self, vectoradd_tess):
        params = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
        b = np.array([4.0, 5.0, 6.0], dtype=np.float32)

        with pytest.raises(RuntimeError, match=r"torch\.autograd\.grad"):
            torch.func.vjp(
                lambda p: apply_tesseract(vectoradd_tess, {"a": p, "b": b})["c"],
                params,
            )


# ---------------------------------------------------------------------------
# Dtype handling
# ---------------------------------------------------------------------------


class TestDtypes:
    """Verify that different tensor dtypes are handled correctly."""

    def test_float64_input(self, vectoradd_tess):
        a = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64, requires_grad=True)
        b = np.array([4.0, 5.0, 6.0], dtype=np.float64)
        result = apply_tesseract(vectoradd_tess, {"a": a, "b": b})
        result["c"].sum().backward()
        assert a.grad is not None

    def test_float64_gradient_correctness(self, vectoradd_tess):
        a = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64, requires_grad=True)
        b = np.array([4.0, 5.0, 6.0], dtype=np.float64)
        result = apply_tesseract(vectoradd_tess, {"a": a, "b": b})
        result["c"].sum().backward()
        assert torch.allclose(a.grad, torch.ones(3, dtype=torch.float64), atol=1e-6)

    def test_bfloat16_input(self, vectoradd_tess):
        """NumPy has no bfloat16, so it is sent as float32."""
        a = torch.tensor([1.0, 2.0, 3.0], dtype=torch.bfloat16, requires_grad=True)
        b = np.array([4.0, 5.0, 6.0], dtype=np.float32)
        result = apply_tesseract(vectoradd_tess, {"a": a, "b": b})
        assert torch.equal(result["c"], torch.tensor([5.0, 7.0, 9.0]))
        result["c"].sum().backward()
        assert torch.equal(a.grad, torch.ones(3, dtype=torch.bfloat16))

    @pytest.mark.parametrize("name", ["uint4", "bits8", "float4_e2m1fn_x2"])
    def test_dtype_without_a_numpy_stand_in_is_refused(self, vectoradd_tess, name):
        """A dtype NumPy lacks and that has no stand-in raises a clear error."""
        if not hasattr(torch, name):
            pytest.skip(f"torch {torch.__version__} has no {name}")
        a = torch.zeros(3, dtype=getattr(torch, name))
        b = np.array([4.0, 5.0, 6.0], dtype=np.float32)
        with pytest.raises(
            TypeError, match=f"dtype torch.{name} has no NumPy equivalent"
        ):
            apply_tesseract(vectoradd_tess, {"a": a, "b": b})

    def test_bfloat16_tangent(self, vectoradd_tess):
        a = torch.tensor([1.0, 2.0, 3.0], dtype=torch.bfloat16)
        tangent = torch.tensor([1.0, 0.0, 2.0], dtype=torch.bfloat16)
        b = np.array([4.0, 5.0, 6.0], dtype=np.float32)
        with fwAD.dual_level():
            dual = fwAD.make_dual(a, tangent)
            result = apply_tesseract(vectoradd_tess, {"a": dual, "b": b})
            jvp = fwAD.unpack_dual(result["c"]).tangent
        assert torch.equal(jvp, torch.tensor([1.0, 0.0, 2.0]))

    def test_bfloat16_nondifferentiable_input(self, vectoradd_tess):
        """Also on a field whose dtype tesseract-torch does not read."""
        a = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        b = torch.tensor([4.0, 5.0, 6.0], dtype=torch.bfloat16)
        result = apply_tesseract(vectoradd_tess, {"a": a, "b": b})
        assert torch.equal(result["c"], torch.tensor([5.0, 7.0, 9.0]))
        result["c"].sum().backward()
        assert torch.equal(a.grad, torch.ones(3))

    @pytest.mark.skipif(
        not torch.backends.mps.is_available(), reason="no MPS device available"
    )
    def test_float64_gradient_reaches_an_mps_input(self, nonlinear_tess):
        """MPS has no float64, so a Float64 VJP is cast before it is moved there."""
        a = torch.tensor([1.0, 2.0, 3.0], device="mps", requires_grad=True)
        b = torch.tensor([0.5, -1.0, 2.0], device="mps")
        y = apply_tesseract(nonlinear_tess, {"a": a, "b": b})["y"]
        y.sum().backward()
        assert a.grad.device.type == "mps"
        assert a.grad.dtype == torch.float32
        expected = 3 * a.detach().cpu() ** 2 + b.cpu()
        torch.testing.assert_close(a.grad.cpu(), expected)

    def test_complex_gradient_for_a_real_input_is_rejected(
        self, nonlinear_tess, monkeypatch
    ):
        """Casting it to the input's dtype would silently drop the imaginary part."""
        vjp = nonlinear_tess.vector_jacobian_product
        monkeypatch.setattr(
            nonlinear_tess,
            "vector_jacobian_product",
            lambda *args, **kwargs: {
                key: np.asarray(value) * (1 + 1j)
                for key, value in vjp(*args, **kwargs).items()
            },
        )
        a = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64, requires_grad=True)
        b = torch.tensor([0.5, -1.0, 2.0], dtype=torch.float64)
        y = apply_tesseract(nonlinear_tess, {"a": a, "b": b})["y"]
        with pytest.raises(RuntimeError, match="complex"):
            y.sum().backward()

    def test_shared_gradient_is_summed_in_the_vjp_dtype(self, batched_tess):
        """A float32 input shared across the batch gets the float64 sum, rounded once."""
        gen = torch.Generator().manual_seed(0)
        a = torch.randn(1000, 3, generator=gen)
        b = torch.randn(3, generator=gen)
        c = np.zeros(3)
        grads = []
        for dtype in (torch.float32, torch.float64):
            shared = b.to(dtype).clone().requires_grad_()
            torch.vmap(
                lambda x, shared=shared: apply_tesseract(
                    batched_tess,
                    {"a": x, "b": shared, "c": c},
                    vmap_method="expand_dims",
                )["y"]
            )(a.to(dtype)).sum().backward()
            grads.append(shared.grad)
        assert torch.equal(grads[0], grads[1].float())


# ---------------------------------------------------------------------------
# Gradient accumulation and multiple backward passes
# ---------------------------------------------------------------------------


class TestGradientAccumulation:
    def test_gradient_accumulates(self, vectoradd_tess):
        """Calling backward twice accumulates gradients."""
        a = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, requires_grad=True)
        b = np.array([4.0, 5.0, 6.0], dtype=np.float32)

        for _ in range(2):
            result = apply_tesseract(vectoradd_tess, {"a": a, "b": b})
            result["c"].sum().backward()

        # Gradient accumulated twice: 1 + 1 = 2
        assert torch.allclose(a.grad, torch.full((3,), 2.0), atol=1e-4)

    def test_gradient_after_zero_grad(self, vectoradd_tess):
        """Zeroing grad between backward calls gives fresh gradients."""
        a = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, requires_grad=True)
        b = np.array([4.0, 5.0, 6.0], dtype=np.float32)

        result = apply_tesseract(vectoradd_tess, {"a": a, "b": b})
        result["c"].sum().backward()
        a.grad.zero_()

        result = apply_tesseract(vectoradd_tess, {"a": a, "b": b})
        result["c"].sum().backward()
        assert torch.allclose(a.grad, torch.ones(3), atol=1e-4)


# ---------------------------------------------------------------------------
# torch.no_grad and detached tensors
# ---------------------------------------------------------------------------


class TestNoGradAndDetach:
    def test_no_grad_context(self, vectoradd_tess):
        """apply_tesseract works inside torch.no_grad()."""
        a = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        b = np.array([4.0, 5.0, 6.0], dtype=np.float32)

        with torch.no_grad():
            result = apply_tesseract(vectoradd_tess, {"a": a, "b": b})

        assert torch.allclose(result["c"], torch.tensor([5.0, 7.0, 9.0]))
        assert not result["c"].requires_grad

    def test_detached_input(self, vectoradd_tess):
        """Detached tensors work but produce no gradient."""
        a = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        b = np.array([4.0, 5.0, 6.0], dtype=np.float32)

        result = apply_tesseract(vectoradd_tess, {"a": a.detach(), "b": b})
        assert torch.allclose(result["c"], torch.tensor([5.0, 7.0, 9.0]))
        assert not result["c"].requires_grad


# ---------------------------------------------------------------------------
# Multiple differentiable inputs
# ---------------------------------------------------------------------------


class TestMultipleDiffInputs:
    def test_backward_multiple_diff_inputs(self, nested_tess):
        """Backward pass with multiple differentiable inputs produces correct grads."""
        a = torch.tensor(5.0, requires_grad=True)
        v = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)

        result = apply_tesseract(
            nested_tess,
            {
                "scalars": {"a": a, "b": 2.0},
                "vectors": {
                    "v": v,
                    "w": np.array([0.0, 1.0, 2.0], dtype=np.float32),
                },
                "other_stuff": {"s": "hello", "i": 42, "f": 3.14},
            },
        )

        # new_a = a * 10 + b => d(new_a)/da = 10
        result["scalars"]["a"].backward()
        assert torch.allclose(a.grad, torch.tensor(10.0), atol=1e-4)

    def test_jvp_multiple_diff_inputs(self, nested_tess):
        """Forward-mode JVP with multiple differentiable inputs."""
        a = torch.tensor(5.0)
        v = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
        tangent_a = torch.tensor(1.0)
        tangent_v = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32)

        with fwAD.dual_level():
            a_dual = fwAD.make_dual(a, tangent_a)
            v_dual = fwAD.make_dual(v, tangent_v)

            result = apply_tesseract(
                nested_tess,
                {
                    "scalars": {"a": a_dual, "b": 2.0},
                    "vectors": {
                        "v": v_dual,
                        "w": np.array([0.0, 1.0, 2.0], dtype=np.float32),
                    },
                    "other_stuff": {"s": "hello", "i": 42, "f": 3.14},
                },
            )

            _, tangent_out_a = fwAD.unpack_dual(result["scalars"]["a"])
            _, tangent_out_v = fwAD.unpack_dual(result["vectors"]["v"])

        # new_a = a * 10 + b => d(new_a)/da = 10
        assert torch.allclose(tangent_out_a, torch.tensor(10.0), atol=1e-4)
        # new_v = v * 10 + w => d(new_v)/dv tangent = 10 * [1, 0, 0]
        assert torch.allclose(tangent_out_v, torch.tensor([10.0, 0.0, 0.0]), atol=1e-4)


# ---------------------------------------------------------------------------
# Scalar (0-d) tensors
# ---------------------------------------------------------------------------


class TestScalarTensors:
    def test_scalar_input_forward(self, nested_tess):
        """Scalar (0-d) tensor inputs work in forward pass."""
        a = torch.tensor(5.0)
        result = apply_tesseract(
            nested_tess,
            {
                "scalars": {"a": a, "b": 2.0},
                "vectors": {
                    "v": torch.tensor([1.0, 2.0, 3.0]),
                    "w": np.array([0.0, 1.0, 2.0], dtype=np.float32),
                },
                "other_stuff": {"s": "hello", "i": 42, "f": 3.14},
            },
        )
        assert torch.allclose(result["scalars"]["a"], torch.tensor(52.0))

    def test_scalar_input_backward(self, nested_tess):
        """Scalar (0-d) tensor inputs support backward."""
        a = torch.tensor(5.0, requires_grad=True)
        result = apply_tesseract(
            nested_tess,
            {
                "scalars": {"a": a, "b": 2.0},
                "vectors": {
                    "v": torch.tensor([1.0, 2.0, 3.0]),
                    "w": np.array([0.0, 1.0, 2.0], dtype=np.float32),
                },
                "other_stuff": {"s": "hello", "i": 42, "f": 3.14},
            },
        )
        result["scalars"]["a"].backward()
        assert torch.allclose(a.grad, torch.tensor(10.0), atol=1e-4)


# ---------------------------------------------------------------------------
# Input type variations
# ---------------------------------------------------------------------------


class TestInputTypeVariations:
    def test_all_numpy_inputs(self, vectoradd_tess):
        """All-numpy inputs (no torch tensors) work correctly."""
        a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        b = np.array([4.0, 5.0, 6.0], dtype=np.float32)
        result = apply_tesseract(vectoradd_tess, {"a": a, "b": b})
        # Differentiable outputs are always torch tensors
        assert isinstance(result["c"], torch.Tensor)
        assert torch.allclose(result["c"], torch.tensor([5.0, 7.0, 9.0]))

    def test_all_torch_inputs(self, vectoradd_tess):
        """All-torch inputs (including non-diff) work correctly."""
        a = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        b = torch.tensor([4.0, 5.0, 6.0])
        result = apply_tesseract(vectoradd_tess, {"a": a, "b": b})
        assert torch.allclose(result["c"], torch.tensor([5.0, 7.0, 9.0]))
        result["c"].sum().backward()
        assert torch.allclose(a.grad, torch.ones(3), atol=1e-4)

    def test_negative_view_input(self, nonlinear_tess):
        """A tensor with the negative bit set, as ``.imag`` of a conjugate is, works.

        Neither NumPy nor a device transport can represent the lazy bit.
        """
        base = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64, requires_grad=True)
        zeros = torch.zeros(3, dtype=torch.float64)
        a = torch.complex(zeros, base).conj().imag
        assert a.is_neg()
        b = torch.tensor([0.5, -1.0, 2.0], dtype=torch.float64)

        y = apply_tesseract(nonlinear_tess, {"a": a, "b": b})["y"]
        a_ref = -base.detach()
        torch.testing.assert_close(y, a_ref**3 + b * a_ref)
        y.sum().backward()
        torch.testing.assert_close(base.grad, -(3 * a_ref**2 + b))

    def test_python_list_for_non_diff(self, vectoradd_tess):
        """Python lists for non-differentiable inputs work."""
        a = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        b = [4.0, 5.0, 6.0]
        result = apply_tesseract(vectoradd_tess, {"a": a, "b": b})
        assert torch.allclose(result["c"], torch.tensor([5.0, 7.0, 9.0]))


# ---------------------------------------------------------------------------
# Autograd graph integrity
# ---------------------------------------------------------------------------


class TestAutogradGraphIntegrity:
    def test_output_has_grad_fn(self, vectoradd_tess):
        """Output tensor has grad_fn when input requires grad."""
        a = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        b = np.array([4.0, 5.0, 6.0], dtype=np.float32)
        result = apply_tesseract(vectoradd_tess, {"a": a, "b": b})
        assert result["c"].grad_fn is not None

    def test_output_no_grad_fn_when_no_grad(self, vectoradd_tess):
        """Output tensor has no grad_fn when no input requires grad."""
        a = torch.tensor([1.0, 2.0, 3.0])
        b = np.array([4.0, 5.0, 6.0], dtype=np.float32)
        result = apply_tesseract(vectoradd_tess, {"a": a, "b": b})
        assert result["c"].grad_fn is None

    def test_retain_graph(self, vectoradd_tess):
        """retain_graph=True allows multiple backward calls on the same graph."""
        a = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        b = np.array([4.0, 5.0, 6.0], dtype=np.float32)
        result = apply_tesseract(vectoradd_tess, {"a": a, "b": b})
        result["c"].sum().backward(retain_graph=True)
        grad1 = a.grad.clone()
        a.grad.zero_()
        result["c"].sum().backward()
        assert torch.allclose(grad1, a.grad)

    def test_higher_order_grad_not_supported(self, nonlinear_tess):
        """Differentiating a gradient through a Tesseract raises.

        The VJP call is opaque to autograd, so the backward pass itself is not
        differentiable. With another term in the loss, a second derivative
        must not silently leave out the Tesseract's share. The first-order
        gradient taken with create_graph=True is still correct.
        """
        a = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64, requires_grad=True)
        b = torch.tensor([0.5, -1.0, 2.0], dtype=torch.float64)
        y = apply_tesseract(nonlinear_tess, {"a": a, "b": b})["y"]
        loss = y.sum() + (a**3).sum()
        (grad_a,) = torch.autograd.grad(loss, a, create_graph=True)
        torch.testing.assert_close(grad_a, 6 * a.detach() ** 2 + b)
        with pytest.raises(RuntimeError, match="does not support higher-order"):
            torch.autograd.grad(grad_a.sum(), a)

    def test_higher_order_grad_wrt_cotangent_not_supported(self, nonlinear_tess):
        """The gradient depends on the cotangent too, which must not be dropped either."""
        a = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64, requires_grad=True)
        b = torch.tensor([0.5, -1.0, 2.0], dtype=torch.float64)
        y = apply_tesseract(nonlinear_tess, {"a": a, "b": b})["y"]
        v = torch.ones(3, dtype=torch.float64, requires_grad=True)
        (grad_a,) = torch.autograd.grad(y, a, v, create_graph=True)
        with pytest.raises(RuntimeError, match="does not support higher-order"):
            torch.autograd.grad(grad_a.sum(), v)

    def test_reverse_over_forward_not_supported(self, nonlinear_tess):
        """Differentiating a forward-mode tangent raises, like a gradient does.

        The JVP call is opaque to autograd too, so with another term in the
        loss a derivative of the tangent must not silently leave out the
        Tesseract's share. The tangent itself is still correct.
        """
        a = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64, requires_grad=True)
        b = torch.tensor([0.5, -1.0, 2.0], dtype=torch.float64)
        with fwAD.dual_level():
            dual_a = fwAD.make_dual(a, torch.ones(3, dtype=torch.float64))
            y = apply_tesseract(nonlinear_tess, {"a": dual_a, "b": b})["y"]
            tangent = fwAD.unpack_dual(y).tangent
        torch.testing.assert_close(tangent, 3 * a.detach() ** 2 + b)
        with pytest.raises(RuntimeError, match="does not support higher-order"):
            torch.autograd.grad(tangent.sum() + (a**2).sum(), a)

    def test_reverse_over_forward_wrt_tangent_not_supported(self, nonlinear_tess):
        """The output tangent depends on the input tangent, even an all-zero one."""
        a = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
        b = torch.tensor([0.5, -1.0, 2.0], dtype=torch.float64)
        v = torch.zeros(3, dtype=torch.float64, requires_grad=True)
        with fwAD.dual_level():
            y = apply_tesseract(nonlinear_tess, {"a": fwAD.make_dual(a, v), "b": b})
            tangent = fwAD.unpack_dual(y["y"]).tangent
        with pytest.raises(RuntimeError, match="does not support higher-order"):
            torch.autograd.grad(tangent.sum() + (v**2).sum(), v)

    def test_chained_tesseracts(self, vectoradd_tess):
        """Two chained apply_tesseract calls propagate gradients correctly."""
        a = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        b = np.array([4.0, 5.0, 6.0], dtype=np.float32)

        # First call: c = a + b
        r1 = apply_tesseract(vectoradd_tess, {"a": a, "b": b})
        # Second call: d = c + b = a + 2b
        r2 = apply_tesseract(vectoradd_tess, {"a": r1["c"], "b": b})

        r2["c"].sum().backward()
        # d = a + 2b => dd/da = 1
        assert torch.allclose(a.grad, torch.ones(3), atol=1e-4)


# ---------------------------------------------------------------------------
# GPU support (if available)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
class TestCUDA:
    def test_cuda_tensor_forward(self, vectoradd_tess):
        """CUDA tensors are handled (converted to CPU internally)."""
        a = torch.tensor([1.0, 2.0, 3.0], device="cuda")
        b = np.array([4.0, 5.0, 6.0], dtype=np.float32)
        result = apply_tesseract(vectoradd_tess, {"a": a, "b": b})
        assert torch.allclose(result["c"].cpu(), torch.tensor([5.0, 7.0, 9.0]))

    def test_cuda_tensor_backward(self, vectoradd_tess):
        """CUDA tensors support backward pass, with the gradient on the same device.

        Regression test: the VJP result is decoded from the Tesseract's
        response (always host memory here, since this Tesseract uses no device
        transport), but autograd requires the gradient returned for a CUDA
        input to itself be a CUDA tensor -- returning a CPU tensor raises
        "invalid gradient ... expected device cuda:0 but got cpu".
        """
        a = torch.tensor([1.0, 2.0, 3.0], device="cuda", requires_grad=True)
        b = np.array([4.0, 5.0, 6.0], dtype=np.float32)
        result = apply_tesseract(vectoradd_tess, {"a": a, "b": b})
        result["c"].sum().backward()
        assert a.grad is not None
        assert a.grad.device.type == "cuda"
        assert torch.allclose(a.grad.cpu(), torch.ones(3))

    def test_cuda_tensor_backward_mixed_devices(self, nested_tess):
        """Each input's gradient lands on that input's own device, independently.

        ``vectors.v`` (CUDA) and ``scalars.a`` (CPU) are both differentiable
        inputs to the same call; their gradients must not be conflated onto a
        single device. Uses ``v`` (non-scalar) for the CUDA side: PyTorch's
        autograd engine silently accepts a 0-dim CPU gradient for a CUDA
        scalar leaf (it does not enforce the device match for scalars), so
        a scalar input would not actually exercise this fix.
        """
        a = torch.tensor(5.0, requires_grad=True)
        v = torch.tensor([1.0, 2.0, 3.0], device="cuda", requires_grad=True)
        inputs = {
            "scalars": {"a": a, "b": 2.0},
            "vectors": {"v": v, "w": [0.0, 1.0, 2.0]},
            "other_stuff": {"s": "x", "i": 1, "f": 1.0},
        }
        result = apply_tesseract(nested_tess, inputs)
        loss = result["scalars"]["a"].sum() + result["vectors"]["v"].sum()
        loss.backward()
        assert a.grad.device.type == "cpu"
        assert v.grad.device.type == "cuda"
        assert torch.allclose(a.grad, torch.tensor(10.0))
        assert torch.allclose(v.grad.cpu(), torch.full((3,), 10.0))


# ---------------------------------------------------------------------------
# Edge paths in function.py
# ---------------------------------------------------------------------------


class TestFlattenEdgePaths:
    """Shapes the pytree walk has to keep rather than descend into."""

    def test_empty_sub_dict_stays_a_leaf(self):
        """An empty dict is a value, not a branch to walk.

        Recursing into it would yield nothing, so the key would drop out of
        the flattened inputs entirely and never reach the Tesseract.
        """
        from tesseract_torch.function import _flatten_pytree, _prefixes

        tree = {"a": 1, "empty": {}, "nested": {"b": 2}}
        expected = {("a",): 1, ("empty",): {}, ("nested", "b"): 2}
        assert dict(_flatten_pytree(tree)) == expected
        recurse_into = _prefixes([("nested", "b")])
        assert dict(_flatten_pytree(tree, recurse_into=recurse_into)) == expected


class TestPartialForwardTangents:
    """Forward mode when only some differentiable inputs carry a tangent."""

    @pytest.mark.parametrize("seeded", ["a", "b"])
    def test_only_the_seeded_input_is_sent(self, nonlinear_tess, seeded):
        """Seeding one input gives its own term and not the other's.

        The fixture is ``y = a**3 + b*a``, so the two inputs have different
        derivatives and sending the wrong wire would be visible in the value.
        """
        a = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
        b = torch.tensor([0.5, -1.0, 2.0], dtype=torch.float64)
        tangent_in = torch.tensor([2.0, 2.0, 2.0], dtype=torch.float64)

        expected = (3 * a**2 + b) if seeded == "a" else a

        with fwAD.dual_level():
            inputs = {"a": a, "b": b}
            inputs[seeded] = fwAD.make_dual(inputs[seeded], tangent_in)
            out = apply_tesseract(nonlinear_tess, inputs)["y"]
            tangent = fwAD.unpack_dual(out).tangent

        torch.testing.assert_close(tangent, expected * tangent_in)


class TestPathHelpers:
    """The path helpers, which decide where a key ends, exercised directly."""

    def test_a_dotted_key_is_one_segment(self):
        from tesseract_torch.function import _flatten_pytree, _unflatten_pytree

        flat = _flatten_pytree(
            {"params": {"layer.0.weight": 1}}, recurse_into={(), ("params",)}
        )
        assert flat == [(("params", "layer.0.weight"), 1)]
        # The key survives the round trip rather than becoming nested dicts.
        assert _unflatten_pytree(dict(flat)) == {"params": {"layer.0.weight": 1}}

    @staticmethod
    def _wires(tree):
        """Wire name of each differentiable leaf, for a dict-of-arrays field."""
        from tesseract_core.sdk import schema_tree

        from tesseract_torch.function import _differentiable_leaves

        array = {"array_flags": ["DIFFERENTIABLE"]}
        schema = schema_tree.parse(
            {
                "type": "object",
                "properties": {
                    "x": array,
                    "params": {"type": "object", "additionalProperties": array},
                },
            }
        )
        return {
            p: leaf.wire for p, leaf in _differentiable_leaves(schema, tree).items()
        }

    def test_wire_name_puts_the_whole_key_in_the_braces(self):
        tree = {"x": torch.ones(1), "params": {"layer.0.weight": torch.ones(1)}}
        assert self._wires(tree) == {
            ("x",): "x",
            ("params", "layer.0.weight"): "params.{layer.0.weight}",
        }

    def test_wire_name_escapes_braces_and_backslashes_in_the_key(self):
        tree = {"params": {k: torch.ones(1) for k in ("a{b}", "a\\b", "{}")}}
        assert self._wires(tree) == {
            ("params", "a{b}"): r"params.{a\{b\}}",
            ("params", "a\\b"): r"params.{a\\b}",
            # A key spelled like the wildcard is still a concrete key.
            ("params", "{}"): r"params.{\{\}}",
        }

    @pytest.mark.parametrize(
        "path,value,known,expected",
        [
            # An empty dict carries no leaves, so there is nothing to recurse into.
            (("a",), {}, {(), ("a",)}, False),
            # No declared paths means recurse everywhere.
            (("a",), {"b": 1}, None, True),
            (("a",), {"b": 1}, {(), ("a",)}, True),
            (("a",), {"b": 1}, {(), ("c",)}, False),
            # The path of a differentiable leaf itself is not one to recurse into.
            (("a", "b"), {"x": 1}, {(), ("a",)}, False),
        ],
    )
    def test_should_recurse(self, path, value, known, expected):
        from tesseract_torch.function import _should_recurse

        assert _should_recurse(path, value, known) is expected


class TestSpecialCharDictKeys:
    """Dict keys may contain path syntax (dots, braces, backslashes)."""

    @pytest.mark.parametrize(
        "key",
        ["plain", "a/b", "a:b", "layer.0.weight", "a{b", "a}b", "{}", "a\\b"],
    )
    def test_gradient_reaches_dict_key(self, dict_key_tess, key):
        """Each value is a literal key in ``{"params": {key: x}}``, not a path.

        Gradients must flow back to ``x`` whatever characters the key contains.
        """
        x = torch.ones(3, requires_grad=True)
        apply_tesseract(dict_key_tess, {"params": {key: x}})["result"].sum().backward()
        torch.testing.assert_close(x.grad, torch.full((3,), 2.0))
