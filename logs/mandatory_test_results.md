# Drive-Safe Chatbot — Mandatory Test Results

- **Generated at**: 2026-12-29 11:01:27
- **Loaded Policies**: Drive-Safe Comprehensive, Drive-Safe Essential

## Conversation Log

### Turn 1
**Customer:** Hi, I have a 1600cc car. What will my compulsory deductible be?

**Assistant:** For a 1600 cc private car, the compulsory deductible is ₹2,000 per claim under both Drive‑Safe Essential and Drive‑Safe Comprehensive.

- **is_supported:** `True`
- **Verification Status:** `verified_exact`
- **Policy Reference:** Drive-Safe Essential — Page 1 (SECTION 2: DEDUCTIBLES & DISCOUNTS)

<details>
<summary>View Policy Reference</summary>

> | Compulsory Deductible | Private cars with engine capacity above 1500cc | ₹2,000 per claim | Mandatory (No discount) |

</details>

### Turn 2
**Customer:** And what if it were a 2200cc car?

**Assistant:** For a 2200 cc private car, the compulsory deductible is ₹2,000 per claim under both Drive‑Safe Essential and Drive‑Safe Comprehensive.

- **is_supported:** `True`
- **Verification Status:** `verified_exact`
- **Policy Reference:** Drive-Safe Comprehensive — Page 1 (SECTION 2: DEDUCTIBLES & DISCOUNTS)

<details>
<summary>View Policy Reference</summary>

> Compulsory Deductible | Private cars with engine capacity above 1500cc | ₹2,000 per claim

</details>

### Turn 3
**Customer:** Is there an option to reduce my annual premium?

**Assistant:** Yes. Both Drive‑Safe Essential and Drive‑Safe Comprehensive let you choose a voluntary deductible at policy start. By adding an extra ₹2,500 deductible per claim you receive a 10 % discount on your annual own‑damage premium.

- **is_supported:** `True`
- **Verification Status:** `verified_exact`
- **Policy Reference:** Drive-Safe Comprehensive — Page 1 (SECTION 2: DEDUCTIBLES & DISCOUNTS)

<details>
<summary>View Policy Reference</summary>

> Voluntary Deductible | Optional policyholder election at policy inception | Additional ₹2,500 per claim | 10% discount on annual own-damage premium

</details>

### Turn 4
**Customer:** If I choose the ₹2,500 voluntary deductible, would that be in addition to the compulsory deductible for my 2200cc car?

**Assistant:** Yes. For a 2200 cc private car, the ₹2,500 voluntary deductible is added on top of the compulsory ₹2,000 deductible under both Drive‑Safe Essential and Drive‑Safe Comprehensive.

- **is_supported:** `True`
- **Verification Status:** `verified_exact`
- **Policy Reference:** Drive-Safe Comprehensive — Page 1 (SECTION 2: DEDUCTIBLES & DISCOUNTS)

<details>
<summary>View Policy Reference</summary>

> Additional ₹2,500 per claim

</details>

### Turn 5
**Customer:** Does the Comprehensive plan cover my laptop if someone breaks the window and steals it?

**Assistant:** No, the Drive‑Safe Comprehensive plan does not cover a laptop that is stolen after a window is broken. Personal belongings such as laptops kept inside the vehicle are listed as an exclusion.

- **is_supported:** `True`
- **Verification Status:** `verified_normalized`
- **Policy Reference:** Drive-Safe Comprehensive — Page 2 (SECTION 4: GENERAL EXCLUSIONS (NOT COVERED))

<details>
<summary>View Policy Reference</summary>

> Personal Belongings: Loss or theft of personal electronics, laptops, luggage, or valuables kept
inside the vehicle.

</details>

### Turn 6
**Customer:** Can I add Zero Depreciation to the Essential plan instead?

**Assistant:** No, the Zero Depreciation add‑on cannot be added to the Drive‑Safe Essential plan. To get Zero Depreciation you would need to upgrade to the Drive‑Safe Comprehensive plan.

- **is_supported:** `True`
- **Verification Status:** `verified_normalized`
- **Policy Reference:** Drive-Safe Essential — Page 1 (SECTION 3: OPTIONAL ADD-ONS ELIGIBILITY)

<details>
<summary>View Policy Reference</summary>

> Optional add-on covers (including Zero Depreciation Cover, Engine Protect, and Roadside
Assistance) are NOT available with Drive-Safe Essential.

</details>

### Unsupported Question Test
**Customer:** What is Drive-Safe's claim settlement ratio and the exact annual premium price in rupees for a 1600cc car?

**Assistant:** I’m sorry, but the provided policy excerpts do not include information about the claim settlement ratio or the exact annual premium for a 1600 cc car.

- **is_supported:** `False`
- **Verification Status:** `unsupported`
