APXCHOL_GPU_CODE(
namespace apxchol { namespace detail {
template<class Prefix, class Value, class Order> struct prefix_before {
    Prefix prefix;
    Value target;
    Order order;
    APXCHOL_GPU_FUNCTION bool operator()(unsigned position) const {
        return order.at_most(prefix[position], target);
    }
};
// The caller owns target formation and unordered-value comparison semantics.
template<class Prefix, class Value, class Order>
APXCHOL_GPU_FUNCTION unsigned gks_upper_bound(Prefix prefix, unsigned first,
        unsigned end, Value target, Order order) {
    const unsigned low = binary_partition(first, end,
        prefix_before<Prefix, Value, Order>{prefix, target, order});
    return low < end ? low : end - 1;
}
}}
)
