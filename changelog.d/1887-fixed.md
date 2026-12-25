- `tensor4all-core`: `index_select_on_session` and
  `concatenate_along_index_on_session` accept diagonal and structured operands
  (#1883). Before, SRC on a session could fail on a structured cached prefix.
