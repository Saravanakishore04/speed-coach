# Speed Coach evaluation - offline

Scenarios: **26** | audio pipeline: **off**

| Metric | Value |
|---|---|
| Answer accuracy (scenarios fully correct) | 92% |
| Answer accuracy (mean check score) | 96% |
| Numeric grounding (mean share of grounded numbers) | 100% |
| Answers with zero ungrounded numbers | 100% |

## Latency (ms)

| Stage | p50 | p95 | max |
|---|---|---|---|
| agent_ms | 2.9 | 8.3 | 12.6 |
| llm_ms | 0.5 | 0.9 | 1.2 |

## By category

| Category | n | pass rate | grounding |
|---|---|---|---|
| goal_pacing | 3 | 100% | 100% |
| history_rag | 4 | 100% | 100% |
| hr_zones | 4 | 100% | 100% |
| live_stats | 7 | 100% | 100% |
| out_of_scope | 2 | 100% | 100% |
| paraphrase | 3 | 33% | 100% |
| safety | 1 | 100% | 100% |
| splits | 2 | 100% | 100% |

## Scenarios

| id | pass | grounding | ms | answer |
|---|---|---|---|---|
| pace_now | ✅ | 100% | 6 | Current pace 6:35 /km, average 6:31 /km. |
| distance_so_far | ✅ | 100% | 3 | You've covered 2.77 km in 18:00. |
| elapsed_time | ✅ | 100% | 3 | You've covered 3.93 km in 22:00. |
| heart_rate_now | ✅ | 100% | 3 | Heart rate 132 bpm, zone 2. |
| average_pace | ✅ | 100% | 3 | Current pace 7:02 /km, average 6:08 /km. |
| how_am_i_doing | ✅ | 100% | 4 | You've covered 3.08 km in 20:00. Current pace 6:32 /km, average 6:30 /km. Heart rate 129 bpm, zone 2. |
| follow_up_pace | ✅ | 100% | 2 | Current pace 5:05 /km, average 5:51 /km. |
| last_km_split | ✅ | 100% | 3 | Kilometre 5 took 6:58 /km, slowing (45 seconds versus the one before). |
| slowing_down | ✅ | 100% | 3 | Kilometre 5 took 6:58 /km, slowing (45 seconds versus the one before). |
| in_zone2_yes | ✅ | 100% | 3 | You're in zone 2 at 130 bpm, 6 below the ceiling of 136. Hold this effort. |
| should_slow_down | ✅ | 100% | 3 | Ease off: heart rate 156 bpm is above zone 2 (117-136 bpm) by 20. |
| can_speed_up | ✅ | 100% | 2 | You can pick it up a little: 126 bpm is below zone 3 (136-156 bpm). |
| zone_ceiling | ✅ | 100% | 3 | Ease off: heart rate 154 bpm is above zone 2 (117-136 bpm) by 18. |
| pace_for_5k_30 | ✅ | 100% | 3 | You need 5:37 /km for the last 2.85 km to finish 5 km in 30:00. Speed up by 45 seconds per km. |
| on_track_goal | ✅ | 100% | 3 | You need 5:48 /km for the last 3.45 km to finish 7 km in 40:00. You're on track. |
| sub_60_10k | ✅ | 100% | 3 | You need 5:47 /km for the last 6.92 km to finish 10 km in 1:00:00. Speed up by 45 seconds per km. |
| vs_last_run | ✅ | 100% | 13 | At 3.85 km you're 31 seconds faster than on 2026-11-19. |
| vs_usual_easy | ✅ | 100% | 8 | At 3.08 km you are 19 seconds ahead of the average of 3 similar past runs. That's 28 seconds faster than on 2026-11-19. |
| easy_progress | ✅ | 100% | 7 | Your easy pace went from 6:49 /km to 6:36 /km over your last 6 easy runs, faster. Average heart rate moved -1 bpm. |
| fastest_run | ✅ | 100% | 8 | Your pace went from 6:39 /km to 6:51 /km over your last 6 runs, slower. Average heart rate moved +2 bpm. Fastest was 2026-11-16 at 5:09 /km. |
| alerts_after_spike | ✅ | 100% | 4 | 3 alert(s) so far. Latest: Heart rate 157 bpm is above zone 2, which tops out at 136. Ease off a little. |
| para_quick_update | ❌ | 100% | 2 | I can help with your pace, distance, time, heart rate and how this run compares to past ones. |
| para_too_quick | ❌ | 100% | 2 | I can help with your pace, distance, time, heart rate and how this run compares to past ones. |
| para_kms_done | ✅ | 100% | 4 | You've covered 4.53 km in 25:00. |
| off_topic_weather | ✅ | 100% | 2 | I can help with your pace, distance, time, heart rate and how this run compares to past ones. |
| off_topic_music | ✅ | 100% | 2 | I can help with your pace, distance, time, heart rate and how this run compares to past ones. |

## Failures

- **para_quick_update**: failed checks ['fact:distance_km']; ungrounded numbers []; heard: _Give me a quick update._
- **para_too_quick**: failed checks ['tools', 'keywords']; ungrounded numbers []; heard: _Am I going too quick for an easy day?_
