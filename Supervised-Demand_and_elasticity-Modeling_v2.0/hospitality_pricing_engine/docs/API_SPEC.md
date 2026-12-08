# Flask REST API

Base URL `http://127.0.0.1:5000`. JSON in and out. No authentication: the server binds to localhost and must sit behind
an authenticating gateway (with a production WSGI server) before any wider exposure.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | status, champion, device (503 if artifacts are missing) |
| POST | `/api/v1/predict-demand` | demand at one or more prices |
| POST | `/api/v1/elasticity` | point, arc and causal DML elasticity |
| POST | `/api/v1/optimize-price` | single-context optimum |
| POST | `/api/v1/optimize-portfolio` | shared-inventory optimum |
| GET | `/api/v1/metrics` | evaluation reports and live latency |

## Context object
| Field | Type | Required | Range |
|---|---|---|---|
| `property_id` | string | yes | P001 to P004 |
| `room_type` | string | yes | Standard, Deluxe, Suite |
| `channel` | string | yes | Direct, OTA, Corporate |
| `stay_date` | string | yes | YYYY-MM-DD |
| `lead_time` | integer | yes | 0 to 180 |
| `competitor_adr` | number | yes | 10 to 10000 |
| `event_intensity` | number | no | 0 to 1 (default 0) |
| `current_price` | number | no | default = competitor ADR |
| `remaining_inventory` | number | no | default = room capacity |
| `commission_rate` | number | no | 0 to 0.6, default by channel |
| `marginal_cost` | number | no | default by room and property |
| `parity_reference_price` | number | no | enables single-context parity |

Unknown fields are rejected. `guardrails` accepts `min_margin_over_cost`, `brand_floor_mult`, `brand_ceiling_mult`,
`max_step_change`, `comp_band: [low, high]` and `enforce_parity`.

## Examples (bash; the responses are abbreviated real output)

### Health
```bash
curl http://127.0.0.1:5000/health
```

### Predict demand
```bash
curl -X POST http://127.0.0.1:5000/api/v1/predict-demand -H "Content-Type: application/json" -d '{
  "context": {"property_id":"P001","room_type":"Deluxe","channel":"OTA","stay_date":"2025-11-14",
              "lead_time":21,"competitor_adr":255,"current_price":260,"remaining_inventory":20},
  "prices": [240, 280]}'
```
```json
{"model":"monotonic_nn","predictions":[
  {"price":240.0,"expected_demand":22.85,"within_price_support":true},
  {"price":280.0,"expected_demand":16.79,"within_price_support":true}]}
```

### Elasticity (optional `price`)
```bash
curl -X POST http://127.0.0.1:5000/api/v1/elasticity -H "Content-Type: application/json" -d '{
  "context": {"property_id":"P001","room_type":"Deluxe","channel":"OTA","stay_date":"2025-11-14",
              "lead_time":21,"competitor_adr":255,"current_price":260}}'
```
```json
{"model":"monotonic_nn","price":260.0,"point_elasticity":-2.01,"causal_dml_elasticity":-1.96,
 "arc":[{"perturbation":-0.15,"price":221.0,"demand":26.57,"arc_elasticity":-1.88,"clipped_to_support":false}]}
```

### Optimize price (optional `objective`, `guardrails`, `curve_points` 0 to 200)
```bash
curl -X POST http://127.0.0.1:5000/api/v1/optimize-price -H "Content-Type: application/json" -d '{
  "context": {"property_id":"P001","room_type":"Deluxe","channel":"OTA","stay_date":"2025-11-14",
              "lead_time":21,"competitor_adr":255,"current_price":260,"remaining_inventory":20},
  "objective": "profit", "guardrails": {"max_step_change": 0.2}}'
```
```json
{"model":"monotonic_nn","objective":"profit",
 "optimal":{"price":257.08,"expected_rooms_sold":20.0,"profit":3336.19},
 "current":{"price":260.0,"expected_rooms_sold":19.56,"profit":3308.73},
 "price_change_pct":-1.12,
 "bounds":{"lo":208.0,"hi":312.0,"lo_source":"step_cap","hi_source":"step_cap","relaxed":[]},
 "active_guardrails":["inventory"],"converged":true}
```

### Optimize portfolio (1 to 30 unique property/room/channel contexts)
```bash
curl -X POST http://127.0.0.1:5000/api/v1/optimize-portfolio -H "Content-Type: application/json" -d '{
  "contexts": [
    {"property_id":"P001","room_type":"Deluxe","channel":"Direct","stay_date":"2025-11-14","lead_time":21,"competitor_adr":255,"current_price":260},
    {"property_id":"P001","room_type":"Deluxe","channel":"OTA","stay_date":"2025-11-14","lead_time":21,"competitor_adr":255,"current_price":260}],
  "total_inventory": 18, "objective": "profit"}'
```
This example is infeasible: demand is 24.9 rooms even at the ceilings.
```json
{"inventory_binding":true,"feasible":false,"solver":"ceiling_rationed","shadow_price_per_room":null,
 "total_expected_demand":24.88,"totals":{"expected_rooms_sold":18.0,"profit":4207.54}}
```
Always check `feasible` before publishing a rate sheet.

### Metrics
```bash
curl http://127.0.0.1:5000/api/v1/metrics
```

## Errors
```json
{"error":{"code":"validation_error","message":"Invalid pricing context",
          "details":["context.channel: must be one of ['Direct', 'OTA', 'Corporate']"]}}
```
| Status | Meaning |
|---|---|
| 400 | validation failure or malformed JSON |
| 404 / 405 | unknown route or method |
| 413 | body over 256 KB |
| 503 | model artifacts missing |
| 500 | unexpected error (details are logged, not returned) |

Every response carries `X-Response-Time-ms`.

In PowerShell, use `Invoke-RestMethod -Method Post -ContentType application/json -Body $json` instead of the bash quoting above.
