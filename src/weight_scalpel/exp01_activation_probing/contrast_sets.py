"""Curated cross-domain summarization contrast probes (Finance, Retail Ops, Shakespeare).

Paired with Healthcare, Python, and SQL summarization probes from Layer 1 to measure
Same-Task / Different-Domain neuron overlap % across 6 maximally diverse domains.
"""

from __future__ import annotations

from dataclasses import dataclass

from weight_scalpel.exp01_activation_probing.builder import TASK_TEMPLATES


@dataclass(frozen=True)
class ContrastProbe:
    id: str
    domain: str
    task: str
    title: str
    input_text: str
    prompt: str


_FINANCE_PASSAGES: list[tuple[str, str]] = [
    (
        "Q3 SaaS Earnings Release",
        "In Q3 FY2026, Meridian Cloud reported revenue of $412.6 million, up 18.4% year-over-year, "
        "driven by a 24% expansion in enterprise annual recurring revenue. GAAP gross margin "
        "improved 190 basis points to 76.2% due to lower cloud-hosting unit costs, while free cash "
        "flow reached $89.4 million. Management raised full-year guidance by $15 million but noted "
        "elongated procurement cycles among European financial-services customers.",
    ),
    (
        "Central Bank Rate Decision",
        "The Monetary Policy Committee voted 7-2 to hold the benchmark overnight rate steady at "
        "4.25%, citing persistent core services inflation at 3.1% despite cooling goods prices. "
        "The committee highlighted resilient labor-market wage growth and signaled that two "
        "consecutive quarters of sub-2.5% core PCE prints would be required before initiating "
        "gradual rate cuts. Ten-year sovereign bond yields rose 11 basis points following the release.",
    ),
    (
        "Corporate Bond Refinancing",
        "Apex Industrial issued $1.2 billion in senior unsecured notes maturing in 2033 at a "
        "5.65% coupon to retire $950 million of floating-rate term loans coming due in 2027. "
        "The transaction extends weighted-average debt maturity from 3.4 to 6.1 years and locks "
        "in fixed interest expense, reducing sensitivity to short-term rate volatility while "
        "keeping net leverage stable at 2.3x adjusted EBITDA.",
    ),
    (
        "Portfolio Risk Attribution",
        "During the March drawdown, the multi-asset balanced fund declined 2.8% versus a 4.1% drop "
        "in its 60/40 benchmark. Active outperformance came primarily from underweight exposure to "
        "long-duration semiconductor equities and a tactical 6% allocation to short-term inflation-"
        "protected treasuries. Portfolio beta dropped to 0.78 and 95% daily Value-at-Risk remained "
        "well inside the mandate limit of 1.25%.",
    ),
    (
        "Bank Credit Loss Provision",
        "Northstar Regional Bank increased its allowance for credit losses by $64 million in Q2, "
        "bringing the reserve ratio to 1.48% of total loans. Delinquencies in office commercial "
        "real estate ticked up from 1.9% to 2.7%, whereas residential mortgage and prime auto "
        "portfolios showed stable charge-offs under 0.35%. CET1 capital remained strong at 11.8%, "
        "exceeding regulatory minimums by 330 basis points.",
    ),
    (
        "FX Hedging Disclosure",
        "Because 43% of Helix Biotech's revenue is denominated in euros and Japanese yen, the "
        "treasury desk executed twelve-month forward contracts covering 70% of forecasted foreign "
        "cash inflows. Unhedged currency translation reduced reported quarterly revenue by $9.2 "
        "million, though derivative mark-to-market gains of $6.8 million offset most of the impact "
        "in other comprehensive income.",
    ),
    (
        "Private Equity Add-On Acquisition",
        "Vanguardia Logistics acquired regional cold-chain carrier FrostLine for $280 million, "
        "representing 9.5x trailing EBITDA. Management expects $18 million in annual run-rate "
        "synergies within 18 months via consolidated fleet maintenance, shared warehouse management "
        "software, and cross-selling refrigerated routes to national grocery accounts.",
    ),
    (
        "Commodity Margin Compression",
        "Global cocoa futures surged 47% over six months due to West African harvest shortfalls, "
        "compressing ConfectionCorp's quarterly gross margin from 41.5% to 36.8%. The company "
        "implemented a 6% list-price increase across premium chocolate lines and reformulated "
        "seasonal assortments to defend operating margins while monitoring volume elasticity.",
    ),
    (
        "Sovereign Wealth Allocation Shift",
        "The Nordic Infrastructure Fund reallocated $3.5 billion from developed-market corporate "
        "credit into grid-scale battery storage and high-voltage transmission assets. The "
        "investment committee cited inflation-indexed regulated returns of 8.5% to 10% and low "
        "correlation with public equity markets as key drivers of the 15-year mandate.",
    ),
    (
        "FinTech Unit Economics Update",
        "PayPulse reduced customer acquisition cost by 22% after shifting merchant onboarding from "
        "field sales to embedded ERP partner integrations. Average merchant payback period "
        "shortened from 14 months to 9.5 months, while net dollar retention held at 114% as "
        "existing merchants adopted automated invoice factoring and instant settlement.",
    ),
]

_RETAIL_OPS_PASSAGES: list[tuple[str, str]] = [
    (
        "Midwest Fulfillment Center Bottleneck",
        "During the November promotional surge, the Columbus fulfillment center saw pick-to-ship "
        "cycle times rise from 4.2 hours to 11.8 hours after conveyor sorter lane 3 experienced "
        "intermittent optical scanner faults. Reassigning 18 associates to manual sortation and "
        "rerouting 22% of Midwest orders to Indianapolis restored next-day SLA compliance to 96.4% "
        "within 48 hours.",
    ),
    (
        "Seasonal Apparel Inventory Markdown",
        "Following an unusually mild autumn across the Northeast, winter outerwear sell-through "
        "trailed plan by 19 percentage points across 140 mall stores. Merchandising initiated a "
        "staged 25% promotional markdown three weeks ahead of schedule and rebalanced 38,000 units "
        "to upper-Midwest stores to protect gross margin dollars and clear floor space for spring.",
    ),
    (
        "Grocery Cold-Chain Shrink Reduction",
        "FreshMart deployed IoT temperature sensors across 310 produce coolers and automated "
        "replenishment triggers tied to point-of-sale scan velocity. Over two quarters, perishable "
        "shrink fell from 4.8% to 3.1% of department sales, saving $4.6 million while improving "
        "in-stock availability on leafy greens and berries from 91% to 97.2%.",
    ),
    (
        "Omnichannel BOPIS Labor Scheduling",
        "Buy-online-pickup-in-store orders grew 34% year-over-year, creating afternoon staging "
        "congestion at urban stores with limited backroom square footage. Operations introduced "
        "dedicated 2-hour wave picking shifts and curbside locker bays, cutting average customer "
        "wait time from 8.5 minutes to 2.7 minutes and raising store NPS by 14 points.",
    ),
    (
        "Supplier Lead-Time Variability",
        "Port congestion in Southeast Asia extended ocean transit times for home-furniture SKUs "
        "from 32 days to 49 days, threatening stockouts ahead of the Labor Day sale. Supply chain "
        "planners increased safety stock buffers by 12 days on top-200 velocity items and shifted "
        "15% of upholstery volume to near-shore Mexican assembly partners.",
    ),
    (
        "Store Planogram Reset Execution",
        "A chain-wide endcap reset across 420 pharmacy locations moved high-margin vitamins to "
        "eye-level shelves and bundled seasonal allergy remedies near checkout queues. Compliance "
        "audits using shelf-edge cameras reached 94% within ten days, lifting category basket "
        "attachment by 11.3% over the following six weeks.",
    ),
    (
        "Reverse Logistics & Returns Triage",
        "E-commerce apparel return rates climbed to 26.5%, straining central returns processing "
        "and delaying resale of prime seasonal inventory by 19 days. Introducing instant store-drop "
        "triage with automated grading allowed 62% of unworn returns to re-enter local store "
        "inventory within 24 hours, recovering $2.9 million in full-price sales.",
    ),
    (
        "Warehouse Slotting Optimization",
        "Re-slotting the Dallas regional distribution center grouped the top 15% fast-moving "
        "consumable SKUs within golden-zone ergonomic racks closest to outbound dock doors. "
        "Forklift travel distance per pallet dropped 28%, picks per labor hour rose from 112 to "
        "147, and overtime staffing expenses decreased by $310,000 in Q1.",
    ),
    (
        "Last-Mile Carrier Mix Rebalancing",
        "After national parcel carriers announced a 6.9% general rate increase and peak residential "
        "surcharges, logistics shifted 40% of regional zone 1-3 shipments to regional carriers "
        "and crowdsourced same-day couriers. Average cost per parcel declined $0.68 while on-time "
        "delivery held steady at 97.8% across metro markets.",
    ),
    (
        "Dynamic Markdown & Safety-Stock Pilot",
        "A 60-store electronics pilot replaced static weekly replenishment rules with daily "
        "probabilistic demand forecasts incorporating local promo calendars and competitor pricing. "
        "Inventory turns improved from 5.1x to 6.3x, working capital tied up in slow-moving "
        "accessories fell 17%, and out-of-stock lost sales dropped by a third.",
    ),
]

_SHAKESPEARE_PASSAGES: list[tuple[str, str]] = [
    (
        "Sonnet 18 (Summer's Day)",
        "Shall I compare thee to a summer's day? Thou art more lovely and more temperate: Rough "
        "winds do shake the darling buds of May, And summer's lease hath all too short a date. "
        "Sometime too hot the eye of heaven shines, And often is his gold complexion dimm'd; "
        "But thy eternal summer shall not fade, Nor lose possession of that fair thou ow'st, "
        "So long as men can breathe or eyes can see, So long lives this, and this gives life to thee.",
    ),
    (
        "Sonnet 29 (Fortune and Men's Eyes)",
        "When, in disgrace with fortune and men's eyes, I all alone beweep my outcast state, And "
        "trouble deaf heaven with my bootless cries, And look upon myself and curse my fate, "
        "Wishing me like to one more rich in hope, Featured like him, like him with friends "
        "possess'd; Yet in these thoughts myself almost despising, Haply I think on thee, and "
        "then my state, Like to the lark at break of day arising, Sings hymns at heaven's gate.",
    ),
    (
        "Sonnet 116 (Marriage of True Minds)",
        "Let me not to the marriage of true minds Admit impediments. Love is not love Which alters "
        "when it alteration finds, Or bends with the remover to remove: O no! it is an ever-fixed "
        "mark That looks on tempests and is never shaken; It is the star to every wandering bark, "
        "Whose worth's unknown, although his height be taken. Love's not Time's fool, though rosy "
        "lips and cheeks Within his bending sickle's compass come; Love alters not with his brief "
        "hours and weeks, But bears it out even to the edge of doom.",
    ),
    (
        "Hamlet (To Be or Not To Be)",
        "To be, or not to be, that is the question: Whether 'tis nobler in the mind to suffer The "
        "slings and arrows of outrageous fortune, Or to take arms against a sea of troubles And by "
        "opposing end them. To die—to sleep, No more; and by a sleep to say we end The heart-ache "
        "and the thousand natural shocks That flesh is heir to. For in that sleep of death what "
        "dreams may come, When we have shuffled off this mortal coil, Must give us pause.",
    ),
    (
        "As You Like It (Seven Ages of Man)",
        "All the world's a stage, And all the men and women merely players; They have their exits "
        "and their entrances, And one man in his time plays many parts, His acts being seven ages. "
        "At first, the infant, Mewling and puking in the nurse's arms. Then the whining schoolboy, "
        "with his satchel And shining morning face, creeping like snail Unwillingly to school. "
        "And then the lover, Sighing like furnace, with a woeful ballad Made to his mistress' eyebrow.",
    ),
    (
        "Macbeth (Tomorrow and Tomorrow)",
        "She should have died hereafter; There would have been a time for such a word. Tomorrow, "
        "and tomorrow, and tomorrow, Creeps in this petty pace from day to day To the last "
        "syllable of recorded time, And all our yesterdays have lighted fools The way to dusty "
        "death. Out, out, brief candle! Life's but a walking shadow, a poor player That struts and "
        "frets his hour upon the stage And then is heard no more.",
    ),
    (
        "The Tempest (Our Revels Now Are Ended)",
        "Our revels now are ended. These our actors, As I foretold you, were all spirits and Are "
        "melted into air, into thin air: And, like the baseless fabric of this vision, The "
        "cloud-capp'd towers, the gorgeous palaces, The solemn temples, the great globe itself, "
        "Yea, all which it inherit, shall dissolve And, like this insubstantial pageant faded, "
        "Leave not a rack behind. We are such stuff As dreams are made on, and our little life "
        "Is rounded with a sleep.",
    ),
    (
        "Julius Caesar (Tide in the Affairs of Men)",
        "There is a tide in the affairs of men, Which, taken at the flood, leads on to fortune; "
        "Omitted, all the voyage of their life Is bound in shallows and in miseries. On such a "
        "full sea are we now afloat, And we must take the current when it serves, Or lose our "
        "ventures. Under your pardon, let us march to Philippi with firm resolve while our "
        "legions stand at their highest strength.",
    ),
    (
        "Merchant of Venice (Quality of Mercy)",
        "The quality of mercy is not strain'd, It droppeth as the gentle rain from heaven Upon "
        "the place beneath: it is twice blest; It blesseth him that gives and him that takes: "
        "'Tis mightiest in the mightiest: it becomes The throned monarch better than his crown; "
        "His sceptre shows the force of temporal power, The attribute to awe and majesty, Wherein "
        "doth sit the dread and fear of kings; But mercy is above this sceptred sway.",
    ),
    (
        "Sonnet 73 (That Time of Year)",
        "That time of year thou mayst in me behold When yellow leaves, or none, or few, do hang "
        "Upon those boughs which shake against the cold, Bare ruin'd choirs, where late the sweet "
        "birds sang. In me thou see'st the twilight of such day As after sunset fadeth in the "
        "west, Which by and by black night doth take away, Death's second self, that seals up all "
        "in rest. This thou perceiv'st, which makes thy love more strong, To love that well which "
        "thou must leave ere long.",
    ),
]


def get_extra_summarization_contrast_probes() -> list[ContrastProbe]:
    """Return 30 matched T1_summarization probes across Finance, Retail Ops, and Shakespeare."""
    out: list[ContrastProbe] = []
    for domain, items in [
        ("finance", _FINANCE_PASSAGES),
        ("retail_ops", _RETAIL_OPS_PASSAGES),
        ("shakespeare", _SHAKESPEARE_PASSAGES),
    ]:
        for idx, (title, passage) in enumerate(items):
            prompt = TASK_TEMPLATES["T1_summarization"].format(input_text=passage)
            out.append(
                ContrastProbe(
                    id=f"contrast_{domain}_T1_{idx:02d}",
                    domain=domain,
                    task="T1_summarization",
                    title=title,
                    input_text=passage,
                    prompt=prompt,
                )
            )
    return out
