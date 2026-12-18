# Copyright (c) 2026, Robert Begg
# Licensed under the MIT License. See LICENSE for more details.
"""
Re-exports dataset epoch helpers from `max_assistant.utils.dataset_epoch` for
functional tests.
"""
from max_assistant.utils.dataset_epoch import fetch_data_epoch, resolve_date_expr

__all__ = ["fetch_data_epoch", "resolve_date_expr"]
