# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Extra Dynamo-specific record metrics.

Metrics derived from Dynamo signals carried in the response stream (SSE
annotation events) rather than from token/timing data.
"""

from typing import ClassVar

from aiperf.common.enums import GenericMetricUnit, MetricConsoleGroup, MetricFlags
from aiperf.common.exceptions import NoMetricValue
from aiperf.common.models import ParsedResponseRecord
from aiperf.metrics import BaseRecordMetric
from aiperf.metrics.metric_dicts import MetricRecordDict


class BypassedPrefillMetric(BaseRecordMetric[int]):
    """Whether the request bypassed remote prefill (conditional-prefill AGG path).

    Returns 1 if the Dynamo frontend router bypassed remote prefill (ran
    prefill+decode together on the decode worker), else 0.

    Source: the Dynamo router emits an SSE annotation event
    ``event: bypassed_prefill`` on the response stream only when it bypasses, so
    its presence == bypassed. Bypass never happens with conditional prefill off,
    so absence == 0 is correct (per-record values average to the bypass rate).
    A record with no SSE responses (non-streaming / errored) yields no value.
    """

    tag = "bypassed_prefill"
    header = "Bypassed Prefill"
    short_header = "Bypassed"
    unit = GenericMetricUnit.RATIO
    display_order = 2100
    flags = MetricFlags.NONE
    console_group = MetricConsoleGroup.NONE
    required_metrics = None

    #: SSE annotation event name emitted by the Dynamo prefill router on bypass.
    #: Matches BYPASS_REMOTE_PREFILL_ANNOTATION in dynamo's prefill_router/mod.rs.
    BYPASS_EVENT: ClassVar[str] = "x-bypass-remote-prefill"

    def _parse_record(
        self,
        record: ParsedResponseRecord,
        record_metrics: MetricRecordDict,
    ) -> int:
        saw_sse = False
        for resp in record.request.responses or []:
            packets = getattr(resp, "packets", None)
            if packets is None:
                continue  # non-SSE response (e.g. plain JSON / binary)
            saw_sse = True
            for p in packets:
                if str(p.name).lower() == "event" and p.value == self.BYPASS_EVENT:
                    return 1
        if not saw_sse:
            raise NoMetricValue("No SSE responses to inspect for bypass annotation")
        return 0
