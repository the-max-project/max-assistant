# Copyright (c) 2025, Robert Begg
# Licensed under the MIT License. See LICENSE for more details.
"""
    Collection of utility functions for working with datetimes to ensure consistent formatting.

"""
from max_assistant.utils.clock import app_clock

def current_datetime() -> dict:
    now = app_clock.now()
    dt_str = now.strftime("%Y-%m-%dT%H:%M")
    day = now.isoweekday()
    month = now.strftime("%B")
    year = now.year
    return {'ISODateTime': dt_str, 'Day': day, 'Month': month, 'Year': year}