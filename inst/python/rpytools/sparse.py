from scipy.sparse import csc_matrix, csr_matrix, spmatrix


def prepare_matrix(x: spmatrix) -> spmatrix:
    """Prepare a CSC, CSR or COO matrix for conversion to an R numeric matrix."""
    cast = x.dtype.kind in "biu"
    if x.format == "coo":
        if not cast:
            return x
        reduce = True
    else:
        # Reading the flag on a new view checks the current indices, even if
        # SciPy cached the result before the original coordinates changed.
        matrix = csc_matrix if x.format == "csc" else csr_matrix
        x = matrix(x, copy=False)
        reduce = not x.has_canonical_format

    if reduce:
        # Combine duplicates in the original dtype for Boolean OR and
        # integer overflow. This also sorts compressed indices for Matrix.
        x = x.copy()
        x.sum_duplicates()

    if cast:
        # Replace the data on our view or copy. Converting through R
        # integers would lose INT_MIN.
        x.data = x.data.astype("float64")
    return x
