- `tensor4all-core`: `outer_product` of two dense tensors and `scale` of a real
  tensor by a complex scalar no longer enter the engine that a runtime shares between
  threads when the result is at most 512 KiB (#1931). Eight threads working on
  independent small tensors waited for each other there: two outer products took about
  400 us per thread instead of 15 us, and now take about 6 us (5 us on one thread).
  Such small calls now also succeed while the calling thread already holds the engine,
  or after the owning context is gone. Larger results and tracked, structured, permuted
  or non-host operands use the engine as before and still return an error there.
