# Resort Booking User Journey

## Scope
This journey is for **resort booking discovery only**.
It does not perform real booking confirmation or point deduction.
The final step is a **payment points preview card**.

## Actors
- Guest (voice/text)
- Resort Agent (Viraj)
- Resort API (`/resorts/nearby`, `/resorts/confirm`, `/resorts/`)
- Frontend (LiveKit + RTVI data channel)

## Mandatory Qualifiers
Before showing resort options, the agent must collect:
- `location`
- `membership_tier` (`ebony`, `ivory`, `jade`)
- `target_date` (`YYYY-MM-DD`)

Optional preference:
- `amenities` (preference-based ranking, not strict filtering), for example: `spa,gym,pool`

## End-to-End Journey
1. Guest intent
- Guest: "I want a resort with a spa."
- Agent asks missing qualifiers one by one:
  - "Which location are you planning for?"
  - "May I know your membership tier (Ebony, Ivory, or Jade)?"
  - "What date would you like to check in?"

2. Preference capture
- Agent asks optional preference:
  - "Any specific amenities besides spa, such as gym or pool?"
- If provided, pass as comma-separated `amenities`.

3. Resort search
- Tool call:
  - `search_nearby_resorts(location, membership_tier, target_date, amenities, top)`
- Backend call:
  - `GET /resorts/nearby?q=<location>&membership_tier=<tier>&target_date=<yyyy-mm-dd>&top=<n>`
- Ranking:
  - Resorts are ranked by amenity preference match first, then distance.

4. Carousel pushed to frontend via LiveKit/RTVI
- Data channel events emitted:
  - `topic: "rtvi"` with:
    - `{"type":"ui-event","event":"resort_carousel","data":{...}}`
  - Compatibility topic:
    - `topic: "resort_carousel"` with same payload
- Frontend renders resort cards/carousel from `data.cards`.

5. Guest explores resort
- Guest selects a resort (name/index/id).
- Optional detail step:
  - Tool call: `get_resort_details(resort_id)`
  - Emits `resort_detail` UI event for frontend detail rendering.

6. Booking preview qualifiers
- Before points preview, collect:
  - `room_type` (`hotel_unit`, `std_room`, `studio`, `1_bedroom`, `2_bedroom`, `suite`)
  - `number_of_nights`

7. Payment preview card
- Tool call:
  - `preview_resort_points_payment(resort_id, membership_tier, target_date, number_of_nights, room_type)`
- Backend call:
  - `GET /resorts/confirm?...`
- Data channel events emitted:
  - `topic: "rtvi"` with:
    - `{"type":"ui-event","event":"payment_preview_card","data":{...}}`
  - Compatibility topics:
    - `topic: "payment_preview"` with payload
    - `topic: "payment_preview_key"` with Redis key

8. Agent confirmation language
- Agent must state this clearly:
  - "This is a preview only. No points have been deducted."

## Frontend Payload Expectations
### `resort_carousel` payload (`data`)
- `journey: "resort_booking"`
- `view: "resort_carousel"`
- `location_query`, `membership_tier`, `target_date`
- `amenity_preferences`
- `user_booking_metadata`
- `cards[]` with:
  - `resort_id`, `resort_name`, `location`, `distance_km`, `rating`, `tier`
  - `available_rooms`, `total_rooms`, `image`, `about`
  - `amenities.resort[]`, `amenities.room[]`
  - `pricing.min_stay_nights`, `pricing.points_per_night.*`

### `payment_preview_card` payload (`data`)
- `journey: "resort_booking"`
- `view: "payment_preview_card"`
- `preview_only: true`
- `resort`
- `booking_summary` (tier, date, season, room_type, nights, points/night, total_points, min_stay)
- `eligibility` (eligible_to_book, upgrade_required, min_stay_satisfied, demand_level, season_notes)
- `warning` (if min stay rule adjusts points)

## Happy Path Conversation Example
1. Guest: "I want a resort with a spa."
2. Agent: asks for location -> tier -> date.
3. Guest provides all qualifiers.
4. Agent calls search tool and pushes carousel.
5. Guest: "Show details for the first one."
6. Agent calls detail tool and explains highlights.
7. Guest: "Preview booking for three nights in a suite."
8. Agent calls preview tool and pushes payment card.
9. Agent: "This is only a preview. No points have been deducted."

## Out of Scope
- Real booking confirmation
- User point balance validation/deduction
- Payment processing
