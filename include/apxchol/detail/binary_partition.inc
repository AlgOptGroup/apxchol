APXCHOL_GPU_CODE(
namespace apxchol { namespace detail {
// First position where the caller's monotone predicate is false.
template<class Position, class Predicate>
APXCHOL_GPU_FUNCTION Position binary_partition(Position first, Position last, Predicate before) {
    while (first < last) {
        const Position middle = first + (last - first) / 2;
        if (before(middle)) first = middle + 1;
        else last = middle;
    }
    return first;
}
}}
)
