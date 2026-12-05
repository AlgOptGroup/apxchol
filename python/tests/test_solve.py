import copy
import inspect
import platform
import warnings
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg, norm as spnorm, spsolve_triangular
import pytest

import apxchol


def test_graph_storage_is_not_a_public_option():
    assert "storage" not in inspect.signature(apxchol.factorize).parameters
    assert "storage" not in inspect.signature(apxchol.Solver).parameters


def grid2d_laplacian(m):
    """2-D m×m grid graph Laplacian (singular, rank n-1), as scipy CSR."""
    n = m * m
    rows, cols = [], []
    for i in range(m):
        for j in range(m):
            v = i * m + j
            if j + 1 < m:
                rows += [v, v + 1]; cols += [v + 1, v]
            if i + 1 < m:
                rows += [v, v + m]; cols += [v + m, v]
    A = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()
    deg = np.asarray(A.sum(axis=1)).ravel()
    L = sp.diags(deg) - A
    return L.tocsr()


def grid2d_sddm(m, shift=0.5):
    """Grid Laplacian + shift·I: full-rank SDDM (positive row sums)."""
    L = grid2d_laplacian(m)
    return (L + shift * sp.eye(L.shape[0])).tocsr()


def random_sddm(n, seed=0):
    """Small SPD diagonally-dominant (SDDM) matrix."""
    rng = np.random.default_rng(seed)
    M = sp.random(n, n, density=0.1, random_state=rng)
    A = (M + M.T).tocsr()
    A.setdiag(0.0)
    A.eliminate_zeros()
    offdiag = np.asarray(np.abs(A).sum(axis=1)).ravel()
    L = sp.diags(offdiag + 1.0) - A      # row-strict diagonal dominance => SDDM
    return L.tocsr()


def test_default_graph_storage_solves_original_system():
    L = grid2d_sddm(5)
    b = np.linspace(-1.0, 1.0, L.shape[0])
    result = apxchol.solve(L, b, rtol=1e-8, maxiter=200)
    assert result.converged
    assert np.linalg.norm(L @ result.x - b) / np.linalg.norm(b) <= 1e-7


def test_retired_storage_is_rejected():
    with pytest.raises(ValueError, match="unknown option 'storage'"):
        apxchol.factorize(grid2d_sddm(3), storage="vec_pool_aos")


def test_laplacian_solve_converges():
    L = grid2d_laplacian(50)
    rng = np.random.default_rng(1)
    b = rng.standard_normal(L.shape[0])
    b -= b.mean()                        # consistent RHS for a singular Laplacian
    res = apxchol.solve(L, b, rtol=1e-8, maxiter=500)
    assert res.converged
    assert res.residual <= 1e-8
    # x recovered up to an additive constant (null space = constants)
    Lx = L @ res.x
    assert np.linalg.norm(Lx - b) / np.linalg.norm(b) <= 1e-6


def test_sddm_solve_converges():
    L = random_sddm(400, seed=2)
    rng = np.random.default_rng(3)
    b = rng.standard_normal(L.shape[0])
    res = apxchol.solve(L, b, rtol=1e-8, maxiter=500)
    assert res.converged
    assert res.residual <= 1e-8
    assert np.linalg.norm(L @ res.x - b) / np.linalg.norm(b) <= 1e-7


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_storage_dtype_preserves_original_system_accuracy(dtype):
    A = random_sddm(80, seed=9)
    b = np.random.default_rng(10).standard_normal(A.shape[0])
    try:
        solver = apxchol.factorize(A, backend="cpu", factor_storage=dtype)
    except RuntimeError as exc:
        assert dtype == np.float16 and str(exc) == "FP16 factor storage requires AVX/F16C or Apple ARM64"
        assert (platform.system(), platform.machine()) != ("Darwin", "arm64"), str(exc)
        pytest.skip("CPU lacks FP16 conversion support")
    result = solver.solve(b)
    assert result.converged
    assert np.linalg.norm(A @ result.x - b) / np.linalg.norm(b) < 1e-8
    assert solver.factor_storage == dtype
    assert solver.chol().dtype == np.float64


def test_factor_reused_across_many_b():
    L = grid2d_laplacian(40)
    solver = apxchol.factorize(L)        # factor built ONCE
    rng = np.random.default_rng(4)
    for _ in range(5):
        b = rng.standard_normal(L.shape[0]); b -= b.mean()
        res = solver.solve(b, rtol=1e-8, maxiter=500)
        assert res.converged
        assert res.residual <= 1e-8


def test_setup_and_solve_seconds_are_reported(tmp_path):
    L = grid2d_laplacian(20)
    solver = apxchol.factorize(L, backend="cpu")
    setup = solver.setup_seconds
    assert isinstance(setup, float) and np.isfinite(setup) and setup > 0.0
    b = np.linspace(-1.0, 1.0, L.shape[0]); b -= b.mean()
    for rhs in (b, np.column_stack((b, -b))):
        res = solver.solve(rhs)
        assert isinstance(res.solve_seconds, float)
        assert np.isfinite(res.solve_seconds) and res.solve_seconds > 0.0
    solver.apply(b)
    assert solver.setup_seconds == setup
    assert copy.copy(solver).setup_seconds == setup
    one_shot = apxchol.solve(L, b, backend="cpu")
    assert np.isfinite(one_shot.solve_seconds) and one_shot.solve_seconds > 0.0
    path = tmp_path / "system.apxchol"
    solver.save(path)
    restored = apxchol.Solver.load(path, backend="cpu")
    assert np.isfinite(restored.setup_seconds) and restored.setup_seconds > 0.0


def test_overlapping_calls_on_one_solver_raise():
    import threading
    L = grid2d_laplacian(150)
    solver = apxchol.factorize(L, backend="cpu", num_threads=1)
    b = np.sin(np.arange(L.shape[0]))
    b -= b.mean()
    expected = solver.solve(b).x
    errors = []
    done = threading.Event()

    def work():
        while not done.is_set():
            try:
                np.testing.assert_array_equal(solver.solve(b).x, expected)
            except RuntimeError as error:
                errors.append(str(error))
                done.set()

    threads = [threading.Thread(target=work) for _ in range(2)]
    for thread in threads:
        thread.start()
    done.wait(timeout=60)
    done.set()
    for thread in threads:
        thread.join()
    assert errors
    assert "in use by another thread" in errors[0]


def test_copies_share_the_factor_and_solve_in_parallel():
    import copy
    from concurrent.futures import ThreadPoolExecutor
    L = grid2d_laplacian(60)
    solver = apxchol.factorize(L, backend="cpu", num_threads=1)
    rhs = [np.sin(np.arange(L.shape[0]) * (k + 1)) for k in range(4)]
    rhs = [b - b.mean() for b in rhs]
    batch = np.column_stack(rhs[:2])
    expected = [(solver.solve(b).x, solver.apply(b)) for b in rhs]
    expected_batch = solver.solve(batch).x
    copies = [copy.copy(solver) for _ in rhs]
    assert all(type(c) is apxchol.Solver and c is not solver for c in copies)
    assert all(c.shape == solver.shape and c.backend == "cpu" for c in copies)

    def work(k):
        own = copies[k]
        return own.solve(rhs[k]).x, own.apply(rhs[k]), own.solve(batch).x

    with ThreadPoolExecutor(max_workers=4) as pool:
        for _ in range(3):
            for k, (x, z, xb) in enumerate(pool.map(work, range(4))):
                np.testing.assert_array_equal(x, expected[k][0])
                np.testing.assert_array_equal(z, expected[k][1])
                np.testing.assert_array_equal(xb, expected_batch)
    del solver
    np.testing.assert_array_equal(copies[0].solve(rhs[0]).x, expected[0][0])


def test_aslinearoperator_helps_scipy_cg():
    L = grid2d_laplacian(40)
    rng = np.random.default_rng(5)
    b = rng.standard_normal(L.shape[0]); b -= b.mean()
    M = apxchol.factorize(L).aslinearoperator()
    _, info_pre = cg(L, b, M=M, rtol=1e-6, maxiter=2000)
    _, info_un = cg(L, b, rtol=1e-6, maxiter=50)     # unpreconditioned, capped low
    # Preconditioned converges (info==0); the capped unpreconditioned run does not.
    assert info_pre == 0
    assert info_un != 0


def test_apply_shape_and_finiteness():
    L = grid2d_laplacian(20)
    solver = apxchol.factorize(L)
    r = np.random.default_rng(6).standard_normal(L.shape[0])
    z = solver.apply(r)
    assert z.shape == (L.shape[0],)
    assert np.all(np.isfinite(z))
    assert np.linalg.norm(z) > 0.0     # non-trivial preconditioner action


def test_apply_vector_owns_result_after_solver_destruction():
    slv = apxchol.factorize(grid2d_sddm(7), backend="cpu")
    r = np.random.default_rng(6).standard_normal(slv.shape[0])
    z = slv.apply(r)
    expected = z.copy()
    slv.apply(-r)
    r.fill(0)
    del slv
    assert z.dtype == np.float64 and z.flags.writeable
    np.testing.assert_array_equal(z, expected)
    z[0] += 1
    expected[0] += 1
    np.testing.assert_array_equal(z, expected)


def test_non_square_raises():
    A = sp.csr_matrix(np.ones((3, 4)))
    with pytest.raises(ValueError):
        apxchol.factorize(A)


def test_b_length_mismatch_raises():
    L = grid2d_laplacian(10)
    solver = apxchol.factorize(L)
    with pytest.raises(ValueError):
        solver.solve(np.ones(L.shape[0] + 1))


@pytest.mark.parametrize("entry", ["Solver", "factorize", "solve"])
@pytest.mark.parametrize("imaginary", [0.0, 0.5])
def test_complex_operator_is_rejected_before_cast(entry, imaginary):
    # For nonzero imaginary parts, discarding them changes this Hermitian system.
    A = sp.csr_matrix([[2.0, -1.0 + imaginary * 1j],
                       [-1.0 - imaginary * 1j, 2.0]])
    call = getattr(apxchol, entry)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="A must be real"):
            if entry == "solve":
                call(A, np.array([1.0, 2.0]))
            else:
                call(A)


@pytest.mark.parametrize("route, argument", [
    ("one_shot", "b"), ("reusable", "b"), ("reusable", "x0"),
])
@pytest.mark.parametrize("imaginary", [0.0, 0.5])
def test_complex_solve_input_is_rejected_before_cast(route, argument, imaginary):
    A = sp.csr_matrix([[2.0, -1.0], [-1.0, 2.0]])
    vector = np.array([1.0 + imaginary * 1j, 2.0 - imaginary * 1j])
    b = vector if argument == "b" else A @ vector.real
    kwargs = {"x0": vector} if argument == "x0" else {}
    slv = apxchol.factorize(A) if route == "reusable" else None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match=f"{argument} must be real"):
            if route == "one_shot":
                apxchol.solve(A, b)
            else:
                # With x0, stripping its imaginary part would yield an exact guess.
                slv.solve(b, **kwargs)


@pytest.mark.parametrize("entry", ["apply", "aslinearoperator"])
@pytest.mark.parametrize("imaginary", [0.0, 0.5])
def test_complex_apply_input_is_rejected_before_cast(entry, imaginary):
    slv = apxchol.factorize(sp.csr_matrix([[2.0, -1.0], [-1.0, 2.0]]))
    r = np.array([1.0 + imaginary * 1j, 2.0 - imaginary * 1j])
    apply = slv.apply if entry == "apply" else getattr(slv, entry)().matvec
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="r must be real"):
            apply(r)


@pytest.mark.parametrize("dtype", [np.int64, np.float32, np.float64])
def test_supported_real_dtypes_preserve_solve_and_apply(dtype):
    A = sp.csr_matrix([[4, -1], [-1, 3]], dtype=dtype)
    b = np.array([1, 2], dtype=dtype)
    x0 = np.array([0, 1], dtype=dtype)
    slv = apxchol.factorize(A)
    for result in (slv.solve(b, x0=x0, rtol=1e-10),
                   apxchol.solve(A, b, rtol=1e-10)):
        assert result.converged
        assert result.x.dtype == np.float64
        assert np.linalg.norm(A @ result.x - b) / np.linalg.norm(b) <= 1e-9

    expected = slv.apply(b.astype(np.float64))
    for result in (slv.apply(b), slv.aslinearoperator() @ b):
        assert result.dtype == np.float64
        assert np.all(np.isfinite(result))
        np.testing.assert_allclose(result, expected, rtol=1e-12, atol=0.0)


# ── operator contract: the class is asserted, not sniffed at ─────────────────


def grid2d_adjacency(m):
    """2-D m×m grid ADJACENCY matrix (no diagonal, positive off-diagonals)."""
    L = grid2d_laplacian(m)
    return (sp.diags(L.diagonal()) - L).tocsr()


def test_adjacency_input_raises_with_a_diagnosis():
    """An adjacency matrix used to factor to zero fill and report

    `converged=False` with no explanation. It is now refused by the
    positive-diagonal condition of the operator contract -- a hard PSD
    violation -- with the explicit conversion named."""
    A = grid2d_adjacency(10)
    with pytest.raises(ValueError) as exc:
        apxchol.factorize(A)
    msg = str(exc.value)
    # (a) which condition failed, with counts
    assert "Condition FAILED: positive diagonal" in msg
    assert f"{A.shape[0]} of {A.shape[0]} non-empty rows" in msg
    # (b) the class apxchol is defined on
    assert "apxchol solves symmetric SDDM / Laplacian operators" in msg
    # (c) the one-line fix, naming the helper
    assert "ADJACENCY matrix" in msg
    assert "apxchol.as_operator(M)" in msg


def test_every_public_entry_rejects_an_adjacency_matrix():
    A = grid2d_adjacency(8)
    b = np.ones(A.shape[0])
    for call in (lambda: apxchol.factorize(A),
                 lambda: apxchol.Solver(A),
                 lambda: apxchol.solve(A, b)):
        with pytest.raises(ValueError, match="Condition FAILED: positive diagonal"):
            call()


def test_a_row_without_a_positive_diagonal_is_refused_as_such():
    """The diagonal condition is about PSD, not about spotting adjacency

    matrices: one bad row is enough, and the message must NOT then suggest a
    conversion that would not help."""
    A = grid2d_sddm(10).tolil()
    A[3, 3] = -1.0
    with pytest.raises(ValueError) as exc:
        apxchol.factorize(A.tocsc())
    msg = str(exc.value)
    assert "Condition FAILED: positive diagonal" in msg
    assert "first at row 3" in msg
    assert "ADJACENCY" not in msg


def test_positive_offdiagonals_on_a_positive_diagonal_are_lumped_not_rejected():
    """A nearly-SDDM SPD operator (mixed-sign FEM/structural matrices look

    like this) is repaired by M-matrix lumping, not refused -- and the
    preconditioner-only transform leaves the caller's matrix alone."""
    A = grid2d_sddm(10).tolil()
    A[0, 3] = +0.25              # a positive off-diagonal on a positive diagonal
    A[3, 0] = +0.25
    A = A.tocsc()
    before = A.copy()
    assert (A.diagonal() > 0).all()

    s = apxchol.factorize(A)
    assert s.lumped_offdiag == 2         # both triangles of the one pair
    # the caller's matrix is untouched
    assert (A != before).nnz == 0

    b = np.ones(A.shape[0])
    res = s.solve(b, rtol=1e-8, maxiter=500)
    assert res.converged
    # ... and the residual is against the TRUE operator, not the lumped one
    assert np.linalg.norm(b - A @ res.x) / np.linalg.norm(b) < 1e-7


def test_a_pure_laplacian_reports_no_lumping():
    s = apxchol.factorize(grid2d_laplacian(10))
    assert s.lumped_offdiag == 0


def test_mixed_sign_operator_with_positive_diagonal_still_solves():
    """The class the narrow rule protects: positive diagonal, mixed off-signs."""
    A = grid2d_sddm(20).tolil()
    for i in range(0, 100, 7):   # sprinkle positive off-diagonals
        A[i, i + 1] = +0.1
        A[i + 1, i] = +0.1
    A = A.tocsc()
    rng = np.random.default_rng(11)
    b = rng.standard_normal(A.shape[0])
    res = apxchol.solve(A, b, rtol=1e-8, maxiter=500)
    assert res.converged
    assert np.linalg.norm(A @ res.x - b) / np.linalg.norm(b) < 1e-6


# ── apxchol.as_operator: the rule shared with the CLI's --convert-input ─────


def grid2d_sddm_matrix(m):
    return (grid2d_laplacian(m) + 0.1 * sp.eye(m * m)).tocsc()


def degree_minus(A):
    """D - A with D the row sums of A, self-loops included: the textbook form."""
    return sp.diags(np.asarray(A.sum(axis=1)).ravel()) - A


@pytest.mark.parametrize("make", [grid2d_laplacian, grid2d_sddm_matrix])
def test_as_operator_returns_a_valid_operator_unchanged(make):
    L = make(8)
    assert apxchol.as_operator(L) is L


def test_as_operator_converts_an_adjacency_matrix():
    A = grid2d_adjacency(12)
    L = apxchol.as_operator(A)
    assert sp.issparse(L) and L.format == "csc" and L.dtype == np.float64
    assert abs(L - degree_minus(A)).max() == 0.0


def test_as_operator_round_trips_an_adjacency_matrix_into_a_solve():
    L = apxchol.as_operator(grid2d_adjacency(30))
    rng = np.random.default_rng(23)
    b = rng.standard_normal(L.shape[0]); b -= b.mean()
    res = apxchol.solve(L, b, rtol=1e-8, maxiter=500)
    assert res.converged
    assert np.linalg.norm(L @ res.x - b) / np.linalg.norm(b) <= 1e-6


def test_as_operator_cancels_self_loops():
    A = grid2d_adjacency(6).tolil()
    A[0, 0] = 5.0
    A[4, 4] = 2.0
    A = A.tocsc()
    L = apxchol.as_operator(A)
    assert abs(L - degree_minus(A)).max() == 0.0
    assert L[0, 0] == pytest.approx(2.0)   # degree of a grid corner, not 2 + 5
    assert abs(L.sum(axis=1)).max() == pytest.approx(0.0)


def test_as_operator_converts_a_boolean_pattern():
    A = grid2d_adjacency(6).tolil()
    A[0, 0] = 1.0                          # pattern files may carry self-loops
    A = A.tocsc()
    assert abs(apxchol.as_operator(A.astype(bool)) - degree_minus(A)).max() == 0.0


def test_as_operator_leaves_negative_off_diagonals_to_the_solver():
    M = sp.csc_matrix(np.array([[0.0, 1.0, 0.0], [1.0, 0.0, -1.0], [0.0, -1.0, 0.0]]))
    assert apxchol.as_operator(M) is M
    with pytest.raises(ValueError, match="Condition FAILED: positive diagonal"):
        apxchol.factorize(apxchol.as_operator(M))


def test_as_operator_keeps_isolated_vertices_as_zero_rows():
    A = sp.csc_matrix((5, 5))              # no edges at all
    A = A.tolil(); A[1, 2] = 1.0; A[2, 1] = 1.0; A = A.tocsc()
    L = apxchol.as_operator(A)
    assert L.shape == (5, 5)
    assert np.array_equal(L.diagonal(), np.array([0.0, 1.0, 1.0, 0.0, 0.0]))
    assert L[0].nnz == 0


def test_as_operator_handles_explicit_zeros_and_duplicates():
    # explicit stored zero on an edge slot, plus an unmerged duplicate pair
    data = np.array([0.0, 1.5, 1.5, 0.0])
    rows = np.array([1, 2, 1, 2])
    cols = np.array([0, 1, 2, 1])
    A = sp.coo_matrix((data, (rows, cols)), shape=(3, 3)).tocsc()
    A = A + sp.coo_matrix((np.array([0.5, 0.5]), (np.array([1, 2]),
                                                  np.array([2, 1]))),
                          shape=(3, 3)).tocsc()
    L = apxchol.as_operator(A)
    # vertex 0 is isolated (its only entry was an explicit zero)
    assert L.diagonal()[0] == 0.0
    assert L.diagonal()[1] == pytest.approx(2.0)
    assert L[1, 2] == pytest.approx(-2.0)
    assert abs(L.sum(axis=1)).max() == pytest.approx(0.0)


def test_as_operator_accepts_a_weighted_symmetric_adjacency_in_any_format():
    rng = np.random.default_rng(5)
    M = sp.random(60, 60, density=0.08, random_state=rng, format="csr")
    A = (M + M.T).tocsr()
    A.setdiag(0.0); A.eliminate_zeros()
    ref = apxchol.as_operator(A)
    for fmt in ("csc", "coo", "lil", "dok", "csr"):
        L = apxchol.as_operator(A.asformat(fmt))
        assert abs(L - ref).max() == 0.0
    assert abs(ref.sum(axis=1)).max() == pytest.approx(0.0)


def test_as_operator_does_not_mutate_its_input():
    A = sp.csc_matrix(grid2d_adjacency(8))
    nnz, data, indices, indptr = (A.nnz, A.data.copy(), A.indices.copy(),
                                  A.indptr.copy())
    apxchol.as_operator(A)
    assert A.nnz == nnz
    assert np.array_equal(A.data, data)
    assert np.array_equal(A.indices, indices)
    assert np.array_equal(A.indptr, indptr)


def test_as_operator_rejects_bad_input():
    with pytest.raises(ValueError):
        apxchol.as_operator(np.ones((3, 3)))             # dense
    with pytest.raises(ValueError):
        apxchol.as_operator(sp.csc_matrix(np.ones((3, 4))))   # non-square
    with pytest.raises(ValueError):
        apxchol.as_operator(sp.csc_matrix(np.eye(3) * 1j))    # complex
    with pytest.raises(ValueError, match="transpose partner"):
        apxchol.as_operator(sp.csc_matrix(np.triu(np.ones((3, 3)), 1)))
    with pytest.raises(ValueError, match="NaN or infinite"):
        apxchol.as_operator(sp.csc_matrix([[0.0, np.nan], [np.nan, 0.0]]))


@pytest.mark.parametrize("layout", ["coo", "csc"])
def test_duplicate_integer_coefficients_keep_their_sum(layout):
    data = np.array([200, 100, 1], dtype=np.uint8)
    rows = [0, 0, 1]
    if layout == "coo":
        A = sp.coo_matrix((data, (rows, rows)), shape=(2, 2))
    else:
        A = sp.csc_matrix((data, rows, [0, 2, 3]), shape=(2, 2))
    b = np.ones(2)
    result = apxchol.solve(A, b, backend="cpu")
    assert result.converged
    np.testing.assert_allclose(A @ result.x, b, rtol=1e-8)
    np.testing.assert_array_equal(A.data, [200, 100, 1])


@pytest.mark.parametrize("layout", ["coo", "csc"])
def test_duplicate_boolean_entries_represent_one_edge(layout):
    data = np.ones(4, dtype=bool)
    rows = [1, 1, 0, 0]
    if layout == "coo":
        A = sp.coo_matrix((data, (rows, [0, 0, 1, 1])), shape=(2, 2))
    else:
        A = sp.csc_matrix((data, rows, [0, 2, 4]), shape=(2, 2))
    np.testing.assert_array_equal(apxchol.as_operator(A).toarray(), [[1, -1], [-1, 1]])
    assert A.nnz == 4


def csc_with_duplicates(A):
    """Non-canonical CSC: every entry split into two duplicate halves."""
    A = sp.csc_matrix(A)
    indptr, indices, data = [0], [], []
    for j in range(A.shape[1]):
        for k in range(A.indptr[j], A.indptr[j + 1]):
            indices += [A.indices[k], A.indices[k]]
            data += [A.data[k] / 2.0, A.data[k] / 2.0]
        indptr.append(len(indices))
    B = sp.csc_matrix((np.array(data), np.array(indices), np.array(indptr)),
                      shape=A.shape)
    assert not B.has_canonical_format
    return B


def test_input_matrix_is_not_mutated():
    """Canonicalization must happen on a copy, never on the caller's matrix."""
    A = csc_with_duplicates(grid2d_sddm(10))
    nnz, data, indices, indptr = (A.nnz, A.data.copy(), A.indices.copy(),
                                  A.indptr.copy())
    slv = apxchol.factorize(A)
    assert A.nnz == nnz
    assert np.array_equal(A.data, data)
    assert np.array_equal(A.indices, indices)
    assert np.array_equal(A.indptr, indptr)
    # the duplicates were still consolidated for the factorization itself
    b = np.random.default_rng(17).standard_normal(A.shape[0])
    res = slv.solve(b, rtol=1e-8)
    assert res.converged
    assert np.linalg.norm(A @ res.x - b) / np.linalg.norm(b) < 1e-6


# ── factor export ────────────────────────────────────────────────────────────

def test_factor_export_algebra_sddm():
    """G G^T reproduces the permuted matrix."""
    A = grid2d_sddm(30)
    slv = apxchol.factorize(A, seed=7)
    assert slv.sddm
    p = np.argsort(slv.P)                 # original index of the k-th eliminated vertex
    A_perm = A.tocsr()[p][:, p]
    GGt = (slv.chol() @ slv.chol().T).tocsc()
    # G is an APPROXIMATE (sampled) factor — loose bound only.
    assert spnorm(A_perm - GGt) / spnorm(A_perm) < 0.5


def test_factor_export_algebra_laplacian():
    """Same identities for a singular Laplacian, whose last column is empty."""
    A = grid2d_laplacian(20)
    n = A.shape[0]
    slv = apxchol.factorize(A, seed=7)
    assert not slv.sddm
    G = slv.chol()
    assert G.shape == (n, n)
    assert G.dtype == np.float64

    # The installed factor leaves the grounded last row and column empty.
    Gc = G.tocsc()
    assert np.flatnonzero(np.diff(Gc.indptr) == 0).tolist() == [n - 1]
    assert Gc.getrow(n - 1).nnz == 0

    # The G G^T identity holds on the rank-(n−1) subspace: check the leading
    # block, which excludes the grounded row/column.
    p = np.argsort(slv.P)
    A_perm = A.tocsr()[p][:, p]
    GGt = (G @ G.T).tocsc()
    lead = slice(0, n - 1)
    assert (spnorm(A_perm[lead, lead] - GGt[lead, lead])
            / spnorm(A_perm[lead, lead])) < 0.5


def test_export_supports_triangular_solve():
    G = apxchol.factorize(random_sddm(30, seed=5)).chol()
    exact = np.linspace(0.5, 1.5, G.shape[0])
    result = spsolve_triangular(G, G @ exact, lower=True)
    assert result.dtype == np.float64
    np.testing.assert_allclose(result, exact, rtol=1e-12)


@pytest.mark.parametrize("field, values", [
    ("indptr", []), ("indptr", [0, 5, 4]), ("indptr", [1, 2, 4]),
    ("indptr", [0, -1, 4]), ("indptr", [0, 2, 5]),
    ("indices", [0, 2, 0, 1]), ("indices", [0, -1, 0, 1]),
    ("indices", [0, 1, 0]),
])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_binding_rejects_invalid_csc_bounds(field, values, dtype):
    from apxchol import _apxchol

    A = sp.csc_matrix([[2.0, -1.0], [-1.0, 2.0]])
    setattr(A, field, np.asarray(values, dtype=dtype))
    with pytest.raises(ValueError):
        _apxchol.Solver(A.indptr, A.indices, A.data)


@pytest.mark.parametrize("offset_dtype", [np.int32, np.int64])
@pytest.mark.parametrize("index_dtype", [np.int32, np.int64])
@pytest.mark.parametrize("layout", ["sorted", "unsorted", "duplicates", "strided"])
def test_binding_imports_csc_layouts(offset_dtype, index_dtype, layout):
    from apxchol import _apxchol

    A = np.array([[4.0, -1.0], [-1.0, 3.0]])
    indptr, indices, data = [0, 2, 4], [0, 1, 0, 1], [4.0, -1.0, -1.0, 3.0]
    if layout == "unsorted":
        indices, data = [1, 0, 1, 0], [-1.0, 4.0, 3.0, -1.0]
    elif layout == "duplicates":
        indptr, indices = [0, 4, 8], [0, 0, 1, 1, 0, 0, 1, 1]
        data = [2.0, 2.0, -0.5, -0.5, -0.5, -0.5, 1.5, 1.5]
    inputs = (np.array(indptr, dtype=offset_dtype),
              np.array(indices, dtype=index_dtype), np.array(data))
    if layout == "strided":
        inputs = tuple(np.repeat(value, 2)[::2] for value in inputs)
    before = tuple(value.copy() for value in inputs)
    solver = _apxchol.Solver(*inputs, {"factor_storage": "float32"})
    b = np.array([1.0, 2.0])
    result = solver.solve(b, 1e-12, 20)
    np.testing.assert_allclose(A @ result["x"], b, rtol=1e-11, atol=1e-12)
    assert result["converged"]
    assert solver.factor_storage() == "float32"
    assert solver.factor_csc()[2].dtype == np.float64
    for actual, original in zip(inputs, before):
        np.testing.assert_array_equal(actual, original)


@pytest.mark.parametrize("value", [-1.0, 0.0, np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("batched", [False, True])
def test_invalid_tolerance_rejected(value, batched):
    A = sp.csc_matrix([[4.0, -1.0], [-1.0, 3.0]])
    solver = apxchol.factorize(A)
    b = np.ones((2, 2)) if batched else np.ones(2)
    with pytest.raises(ValueError, match="tol"):
        solver.solve(b, rtol=value)


@pytest.mark.parametrize("value", [1.5, np.float64(2), "2"])
def test_iteration_limit_requires_integer(value):
    solver = apxchol.factorize(sp.eye(2, format="csc"))
    with pytest.raises(TypeError):
        solver.solve(np.ones(2), maxiter=value)


@pytest.mark.parametrize("name", ["seed", "num_threads"])
def test_integer_setup_options_do_not_truncate(name):
    with pytest.raises(TypeError):
        apxchol.factorize(sp.eye(2, format="csc"), **{name: 1.5})


def test_omitted_solver_defaults_match_compiled_defaults():
    from apxchol import _apxchol

    solver = apxchol.factorize(grid2d_sddm(8), num_threads=1)
    b = np.ones(solver.shape[0])
    implicit = solver.solve(b)
    explicit = solver.solve(b, rtol=_apxchol.DEFAULT_TOL, maxiter=np.int64(_apxchol.DEFAULT_MAXITER))
    np.testing.assert_array_equal(implicit.x, explicit.x)
    assert (implicit.iterations, implicit.residual, implicit.converged) == (explicit.iterations, explicit.residual, explicit.converged)


@pytest.mark.parametrize("construct", [apxchol.Solver, apxchol.factorize])
@pytest.mark.parametrize("options", [{}, {"seed": np.int64(7)},
                                     {"drop_tolerance": 0, "factor_storage": "float32"}])
def test_factor_settings_match_native_options(construct, options):
    A = grid2d_sddm(8).tocsc()
    solver = construct(A, backend="cpu", num_threads=1, **options)
    native = apxchol._apxchol.Solver(A.indptr, A.indices, A.data,
                                   dict(backend="cpu", num_threads=1, **options))
    G = solver.chol()
    np.testing.assert_array_equal(solver.P, native.perm())
    for actual, expected in zip((G.indptr, G.indices, G.data), native.factor_csc()):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("drop_tolerance", [0, 1])
def test_explicit_factor_settings(drop_tolerance):
    A = grid2d_sddm(6)
    solver = apxchol.factorize(A, backend="cpu", num_threads=1, seed=7,
                               drop_tolerance=drop_tolerance, positive_offdiag_tolerance=0.25,
                               verbose=False)
    b = np.ones(A.shape[0])
    result = solver.solve(b)
    assert result.converged
    assert np.linalg.norm(A @ result.x - b) / np.linalg.norm(b) < 1e-8


@pytest.mark.parametrize("option,value", [("cpu_schedule", "auto"), ("residual_peel", "natural"),
                                         ("positive_offdiag_tolerance", -0.1), ("positive_offdiag_tolerance", 1.1)] +
                         [("drop_tolerance", value) for value in
                          [-1, np.nextafter(1.0, np.inf), 2, np.nan, np.inf, -np.inf]])
def test_invalid_factor_settings_rejected(option, value):
    with pytest.raises(ValueError):
        apxchol.factorize(sp.eye(2, format="csc"), **{option: value})


@pytest.mark.parametrize("option,value", [("partitioner", "block_greedy"), ("sampler", "gks"),
                                         ("degree_quantile", 0.2), ("degree_multiplier", 2),
                                         ("regularization", 0), ("degree_tiebreak", True)])
def test_research_options_are_not_keywords(option, value):
    with pytest.raises(ValueError, match="unknown option"):
        apxchol.factorize(sp.eye(2, format="csc"), **{option: value})


def test_factor_settings_are_per_instance():
    A = grid2d_sddm(6).tocsc()
    b = np.ones(A.shape[0])
    plain = apxchol.factorize(A, backend="cpu", num_threads=1, drop_tolerance=0)
    before = plain.solve(b)
    dropped = apxchol.factorize(A, backend="cpu", num_threads=1, drop_tolerance=1)
    assert dropped.factor_nnz < plain.factor_nnz
    assert dropped.solve(b).converged
    after = plain.solve(b)
    np.testing.assert_array_equal(after.x, before.x)
    assert after.residual == before.residual


def test_placeholder_column_per_component():
    """A k-component Laplacian carries k-1 bare-diagonal placeholder columns.

    The last eliminated column, the grounded one, is empty.
    """
    A = sp.block_diag((grid2d_laplacian(8), grid2d_laplacian(6)), format="csr")
    G = apxchol.factorize(A, seed=7).chol().tocsc()
    single = np.flatnonzero(np.diff(G.indptr) == 1)
    placeholders = single[G.diagonal()[single] == 1.0]
    assert placeholders.shape[0] == 1                 # the other component
    assert np.flatnonzero(np.diff(G.indptr) == 0).tolist() == [A.shape[0] - 1]


def test_apply_matches_explicit_factor_solve():
    """apply(r) == P^T G^{-T} G^{-1} P r, assembled from the exported factor."""
    A = grid2d_sddm(20)
    slv = apxchol.factorize(A, seed=11, factor_storage=np.float32)
    assert slv.sddm
    P = slv.P
    p = np.argsort(P)
    G = slv.chol().tocsr()
    r = np.random.default_rng(12).standard_normal(A.shape[0])

    y = r[p]                                            # to permuted space
    w = spsolve_triangular(G, y, lower=True)
    zp = spsolve_triangular(G.T.tocsr(), w, lower=False)
    z_ref = zp[P]                                       # back to original order

    z = slv.apply(r)
    # fp32 factor values in the SpTRSV + a different traversal order.
    assert np.allclose(z, z_ref, rtol=1e-4, atol=1e-4 * np.abs(z_ref).max())


def test_removed_keep_factor_option_is_rejected():
    with pytest.raises(ValueError, match="unknown option 'keep_factor'"):
        apxchol.factorize(grid2d_sddm(3), keep_factor=False)


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_chol_is_the_installed_preconditioner(dtype):
    """apply(r) == P^T G^{-T} G^{-1} P r for the exported G, dropped and rounded."""
    A = random_sddm(60, seed=3)
    try:
        slv = apxchol.factorize(A, backend="cpu", num_threads=1, factor_storage=dtype,
                                drop_tolerance=0.05)
    except RuntimeError as error:
        if dtype not in ("float16", np.float16) or "FP16 factor storage requires" not in str(error):
            raise
        pytest.skip("CPU lacks FP16 conversion support")
    G = slv.chol().tocsr()
    assert G.nnz == slv.factor_nnz
    p = np.argsort(slv.P)
    r = np.random.default_rng(4).standard_normal(A.shape[0])
    w = spsolve_triangular(G, r[p], lower=True)
    z_ref = spsolve_triangular(G.T.tocsr(), w, lower=False)[slv.P]
    z = slv.apply(r)
    assert np.linalg.norm(z - z_ref) / np.linalg.norm(z_ref) < 1e-5


def test_factor_nnz_and_version():
    A = grid2d_sddm(20)
    slv = apxchol.factorize(A)
    assert slv.factor_nnz > A.shape[0]
    assert isinstance(apxchol.__version__, str) and apxchol.__version__
    assert "Solver" in repr(slv)


# ── options ──────────────────────────────────────────────────────────────────

def test_unknown_option_raises():
    A = grid2d_sddm(10)
    with pytest.raises(ValueError):
        apxchol.factorize(A, no_such_option=1)


def test_removed_stagnation_option_is_rejected():
    with pytest.raises(ValueError, match="unknown option 'stagnation_window'"):
        apxchol.factorize(sp.eye(2, format="csc"), stagnation_window=0)


def test_x0_warm_start_needs_no_iterations():
    A = grid2d_sddm(20)
    slv = apxchol.factorize(A)
    b = np.random.default_rng(15).standard_normal(A.shape[0])
    res = slv.solve(b, rtol=1e-10)
    assert res.converged
    warm = slv.solve(b, rtol=1e-8, x0=res.x)
    assert warm.iterations == 0
    assert warm.converged


def test_removed_tolerance_alias_is_rejected():
    A = grid2d_sddm(3)
    solver = apxchol.factorize(A)
    with pytest.raises(TypeError, match="tol"):
        solver.solve(np.ones(A.shape[0]), **{"tol": 1e-8})
    with pytest.raises(ValueError, match="unknown option 'tol'"):
        apxchol.solve(A, np.ones(A.shape[0]), **{"tol": 1e-8})


def test_solve_into_out_buffer():
    A = grid2d_sddm(12)
    n = A.shape[0]
    b = np.ones(n)
    s = apxchol.factorize(A)
    x = np.zeros(n)
    res = s.solve(b, out=x)
    assert res.x is x                      # solution written into caller memory
    assert res.converged
    assert np.linalg.norm(A @ x - b) / np.linalg.norm(b) < 1e-6

    with pytest.raises(ValueError):
        s.solve(b, out=np.zeros(3))
    with pytest.raises(ValueError):
        s.solve(b, out=np.zeros(n, dtype=np.float32))
    with pytest.raises(ValueError):
        ro = np.zeros(n)
        ro.setflags(write=False)
        s.solve(b, out=ro)


@pytest.mark.parametrize("num_threads", [0, 1, 2])
def test_thread_budget(num_threads):
    A = sp.diags([-np.ones(31), 3 * np.ones(32), -np.ones(31)], [-1, 0, 1], format="csc")
    b = np.linspace(1, 2, 32)
    slv = apxchol.factorize(A, backend="cpu", num_threads=num_threads)
    for _ in range(2):
        result = slv.solve(b)
        assert np.linalg.norm(A @ result.x - b) / np.linalg.norm(b) < 1e-8
        assert np.isfinite(slv.apply(b)).all()
        B = np.column_stack([b, -b])
        result = slv.solve(B)
        assert np.linalg.norm(A @ result.x - B) / np.linalg.norm(B) < 1e-8
        assert np.isfinite(slv.apply(B)).all()


def test_negative_thread_budget():
    with pytest.raises(ValueError, match="num_threads must be nonnegative"):
        apxchol.factorize(sp.eye(4, format="csc"), num_threads=-1)


def test_archive_restores_scipy_helpers(tmp_path):
    A = grid2d_sddm(5)
    original = apxchol.factorize(A, backend="cpu", seed=2)
    path = tmp_path / "scipy.apxchol"
    original.save(path)
    restored = apxchol.Solver.load(path)
    original_factor = original.chol()
    factor = restored.chol()
    np.testing.assert_array_equal(restored.P, original.P)
    np.testing.assert_array_equal(factor.indptr, original_factor.indptr)
    np.testing.assert_array_equal(factor.indices, original_factor.indices)
    np.testing.assert_array_equal(factor.data, original_factor.data)
    rhs = np.arange(A.shape[0], dtype=float)
    np.testing.assert_allclose(restored.aslinearoperator() @ rhs, original.apply(rhs))
    result = restored.solve(rhs)
    assert result.converged
    assert np.linalg.norm(A @ result.x - rhs) / np.linalg.norm(rhs) <= 1e-8


def test_copy_keeps_subclass_attributes():
    import copy

    class Tagged(apxchol.Solver):
        pass

    L = grid2d_laplacian(8)
    solver = Tagged(L, backend="cpu")
    solver.tag = "kept"
    clone = copy.copy(solver)
    assert type(clone) is Tagged and clone.tag == "kept"
    b = np.sin(np.arange(L.shape[0])); b -= b.mean()
    np.testing.assert_array_equal(clone.solve(b).x, solver.solve(b).x)


def test_execution_failures_raise_runtime_error():
    # The solution 1e330 is outside the float64 range: an execution failure,
    # which the native layer reports as std::overflow_error.
    solver = apxchol.factorize(sp.identity(4, format="csc") * 1e-30, backend="cpu")
    with pytest.raises(RuntimeError, match="finite range"):
        solver.solve(np.full(4, 1e300))


def test_boolean_system_matrix_is_rejected():
    # A Boolean matrix is a graph pattern. Only as_operator accepts it.
    A = sp.csc_matrix(np.eye(2, dtype=bool))
    b = np.ones(2)
    for call in (lambda: apxchol.solve(A, b, backend="cpu"),
                 lambda: apxchol.factorize(A, backend="cpu"),
                 lambda: apxchol.Solver.from_csc(A.data, A.indices, A.indptr, backend="cpu")):
        with pytest.raises(ValueError, match="as_operator.*numeric dtype"):
            call()
    # A Boolean diagonal has no edges, so as_operator returns it unchanged.
    # The numeric cast the message names is accepted.
    assert apxchol.solve(A.astype(np.float64), b, backend="cpu").converged
