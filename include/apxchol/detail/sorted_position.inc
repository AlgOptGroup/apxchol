APXCHOL_GPU_CODE(
namespace apxchol { namespace detail {
template<class Position, class Indices> struct integer_before {
    Indices indices;
    Position target;
    APXCHOL_GPU_FUNCTION bool operator()(Position position) const {
        return static_cast<Position>(indices[position]) < target;
    }
};
// Caller retains sorted-range validation and missing-partner policy.
template<class Position, class Indices>
APXCHOL_GPU_FUNCTION Position lower_bound_position(Indices indices,
        Position first, Position last, Position target) {
    return binary_partition(first, last, integer_before<Position, Indices>{indices, target});
}
}}
)
