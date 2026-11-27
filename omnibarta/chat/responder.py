"""Replies in Bangla, English and Banglish, written from facts only.

These are templates, so a price, stock level or rule can only come from the data passed in.
The optional fine-tuned language model (llm.py) can rephrase them behind a fact check.
"""

from __future__ import annotations

from omnibarta.catalog import Product

TEXT: dict[str, dict[str, str]] = {
    "greet": {
        "en": "Hello! I am TinyTech's assistant. Ask about a product, price, delivery, warranty or your order. You can also speak or upload a product photo.",
        "bn": "হ্যালো! আমি TinyTech-এর সহকারী। পণ্য, দাম, ডেলিভারি, ওয়ারেন্টি বা অর্ডার নিয়ে জিজ্ঞাসা করুন। কথা বলে বা পণ্যের ছবি দিয়েও খুঁজতে পারেন।",
        "banglish": "Hello! Ami TinyTech er assistant. Product, dam, delivery, warranty ba order niye jiggesh korun. Kotha bole ba product er chobi diyeo khujte paren.",
    },
    "thanks": {
        "en": "You're welcome! Come back any time.",
        "bn": "আপনাকে ধন্যবাদ! যেকোনো সময় আবার আসবেন।",
        "banglish": "Apnake dhonnobad! Jekono somoy abar asben.",
    },
    "price": {"en": "{name} costs {price}.", "bn": "{name} এর দাম {price}।", "banglish": "{name} er dam {price}."},
    "was": {"en": " (regular price {price})", "bn": " (আগের দাম {price})", "banglish": " (ager dam {price})"},
    "in_stock": {"en": "It is in stock.", "bn": "এটি স্টকে আছে।", "banglish": "Eta stock e ache."},
    "out_stock": {"en": "It is currently out of stock.", "bn": "এটি এখন স্টকে নেই।", "banglish": "Eta ekhon stock e nei."},
    "colours": {"en": "Options: {list}.", "bn": "অপশন: {list}।", "banglish": "Option: {list}."},
    "colour_yes": {"en": "{colour} is available.", "bn": "{colour} কালারটি আছে।", "banglish": "{colour} color ta ache."},
    "colour_no": {"en": "{colour} is not available.", "bn": "{colour} কালারটি নেই।", "banglish": "{colour} color ta nei."},
    "details": {"en": "{name}\nPrice: {price}. {stock}", "bn": "{name}\nদাম: {price}। {stock}", "banglish": "{name}\nDam: {price}. {stock}"},
    "found": {"en": "Here is what I found:", "bn": "আমি এগুলো পেয়েছি:", "banglish": "Ami egula peyechi:"},
    "none_found": {"en": "I found nothing matching that. Try another type or budget.", "bn": "এই অনুযায়ী কিছু পাইনি। অন্য ধরন বা বাজেট বলুন।", "banglish": "Ei onujayi kichu pai ni. Onno type ba budget bolun."},
    "ask_category": {"en": "What are you looking for? For example a mouse, keyboard, gamepad or headphone, and your budget.", "bn": "কী খুঁজছেন? যেমন মাউস, কিবোর্ড, গেমপ্যাড বা হেডফোন, আর আপনার বাজেট বলুন।", "banglish": "Ki khujchen? Jemon mouse, keyboard, gamepad ba headphone, ar apnar budget bolun."},
    "ask_product": {"en": "Which product do you mean? Type its name or upload a photo.", "bn": "কোন পণ্যটির কথা বলছেন? নাম লিখুন বা ছবি দিন।", "banglish": "Kon product er kotha bolchen? Naam likhun ba chobi din."},
    "choose": {"en": "Which one do you mean? Reply 1, 2 or 3.", "bn": "কোনটি বোঝাচ্ছেন? ১, ২ বা ৩ লিখুন।", "banglish": "Konta bujhacchen? 1, 2 ba 3 likhun."},
    "photo_match": {"en": "This looks like this product:", "bn": "ছবিটি এই পণ্যের মতো দেখাচ্ছে:", "banglish": "Chobi ta ei product er moto lagche:"},
    "photo_choices": {"en": "I am not certain. Is it one of these? Reply 1, 2 or 3.", "bn": "আমি নিশ্চিত নই। এগুলোর কোনটি? ১, ২ বা ৩ লিখুন।", "banglish": "Ami sure na. Egulor konta? 1, 2 ba 3 likhun."},
    "photo_none": {"en": "I could not find this product in our shop. Try a clearer photo or type the name.", "bn": "এই পণ্যটি আমাদের দোকানে খুঁজে পাইনি। পরিষ্কার ছবি দিন বা নাম লিখুন।", "banglish": "Ei product ta amader shop e pai ni. Porishkar chobi din ba naam likhun."},
    "return_policy": {"en": "You can return a product within {days} days. Please keep the bill and the original box.", "bn": "{days} দিনের মধ্যে পণ্য ফেরত দিতে পারবেন। বিল এবং আসল বক্স সঙ্গে রাখতে হবে।", "banglish": "{days} diner moddhe product return korte parben. Bill ar original box lagbe."},
    "warranty": {"en": "Every product has a {years} year warranty.", "bn": "সব পণ্যে {years} বছরের ওয়ারেন্টি আছে।", "banglish": "Shob product e {years} bochorer warranty ache."},
    "delivery_inside": {"en": "Delivery inside Dhaka costs {charge} and takes {days} days.", "bn": "ঢাকার ভিতরে ডেলিভারি চার্জ {charge}, সময় {days} দিন।", "banglish": "Dhakar vitore delivery charge {charge}, somoy {days} din."},
    "delivery_outside": {"en": "Delivery outside Dhaka costs {charge}. Our usual delivery time is {days} days.", "bn": "ঢাকার বাইরে ডেলিভারি চার্জ {charge}। সাধারণ ডেলিভারি সময় {days} দিন।", "banglish": "Dhakar baire delivery charge {charge}. Sadharon delivery somoy {days} din."},
    "delivery_both": {"en": "Delivery costs {inside} inside Dhaka and {outside} outside Dhaka. It takes {days} days.", "bn": "ডেলিভারি চার্জ ঢাকার ভিতরে {inside}, ঢাকার বাইরে {outside}। সময় {days} দিন।", "banglish": "Delivery charge Dhakar vitore {inside}, baire {outside}. Somoy {days} din."},
    "payment": {"en": "For payment questions please contact us: {contact}.", "bn": "পেমেন্ট সংক্রান্ত প্রশ্নে যোগাযোগ করুন: {contact}।", "banglish": "Payment er bepare jogajog korun: {contact}."},
    "discount": {"en": "Sale prices are shown on each product. For other offers contact us: {contact}.", "bn": "প্রতিটি পণ্যে বর্তমান অফার মূল্য দেখানো হয়। অন্য অফারের জন্য যোগাযোগ করুন: {contact}।", "banglish": "Protita product e ekhonkar offer dam dekhano hoy. Onno offer er jonno jogajog korun: {contact}."},
    "ask_order": {"en": "Please tell me your order number, for example TT-1001.", "bn": "আপনার অর্ডার নম্বরটি বলুন, যেমন TT-1001।", "banglish": "Apnar order number ta bolun, jemon TT-1001."},
    "order_unknown": {"en": "I could not find order {order} on your account.", "bn": "আপনার অ্যাকাউন্টে {order} অর্ডারটি পাইনি।", "banglish": "Apnar account e {order} order ta pai ni."},
    "order_status": {"en": "Order {order} ({item}, {total}) is {status}.", "bn": "অর্ডার {order} ({item}, {total}): {status}।", "banglish": "Order {order} ({item}, {total}): {status}."},
    "confirm_cancel": {"en": "Do you want to cancel order {order} ({item})? Reply yes or no.", "bn": "{order} অর্ডারটি ({item}) বাতিল করতে চান? হ্যাঁ বা না লিখুন।", "banglish": "{order} order ta ({item}) cancel korte chan? Yes ba no likhun."},
    "cancelled": {"en": "Order {order} has been cancelled.", "bn": "{order} অর্ডারটি বাতিল করা হয়েছে।", "banglish": "{order} order ta cancel kora hoyeche."},
    "cannot_cancel": {"en": "Order {order} is {status}, so it cannot be cancelled here. A person can help: {contact}.", "bn": "{order} অর্ডারটি {status}, তাই এখান থেকে বাতিল করা যাবে না। যোগাযোগ করুন: {contact}।", "banglish": "{order} order ta {status}, tai ekhan theke cancel kora jabe na. Jogajog korun: {contact}."},
    "kept": {"en": "Okay, the order was not cancelled.", "bn": "ঠিক আছে, অর্ডারটি বাতিল করা হয়নি।", "banglish": "Thik ache, order ta cancel kora hoy ni."},
    "yes_or_no": {"en": "Please reply yes or no.", "bn": "অনুগ্রহ করে হ্যাঁ বা না লিখুন।", "banglish": "Doya kore yes ba no likhun."},
    "human": {"en": "I have created support request {ticket}. You can also reach us now: {contact}.", "bn": "আপনার জন্য সাপোর্ট অনুরোধ {ticket} তৈরি করেছি। এখনই যোগাযোগ করতে পারেন: {contact}।", "banglish": "Apnar jonno support request {ticket} khulechi. Ekhoni jogajog korte paren: {contact}."},
    "complaint": {"en": "I am sorry about this. I have recorded complaint {ticket} for our team. Contact: {contact}.", "bn": "আমরা দুঃখিত। আপনার অভিযোগ {ticket} নথিভুক্ত করেছি। যোগাযোগ: {contact}।", "banglish": "Amra dukkhito. Apnar complaint {ticket} record korechi. Jogajog: {contact}."},
    "clarify": {"en": "Sorry, I did not understand. You can ask about a product, price, stock, delivery, warranty, return or your order.", "bn": "দুঃখিত, বুঝতে পারিনি। পণ্য, দাম, স্টক, ডেলিভারি, ওয়ারেন্টি, রিটার্ন বা অর্ডার নিয়ে জিজ্ঞাসা করতে পারেন।", "banglish": "Dukkhito, bujhte pari ni. Product, dam, stock, delivery, warranty, return ba order niye jiggesh korte paren."},
    "out_of_scope": {"en": "I can only help with TinyTech products, orders and shop rules.", "bn": "আমি শুধু TinyTech-এর পণ্য, অর্ডার ও নিয়ম নিয়ে সাহায্য করতে পারি।", "banglish": "Ami shudhu TinyTech er product, order ar niyom niye help korte pari."},
    "heard": {"en": "I heard: \"{text}\"", "bn": "আমি শুনেছি: \"{text}\"", "banglish": "Ami shunechi: \"{text}\""},
    "closest": {"en": "I could not find that exact model. The closest I have (reply with a number):",
                "bn": "ঠিক ওই মডেলটি পাইনি। কাছাকাছি যা আছে (নম্বর লিখুন):",
                "banglish": "Oi model ta paini. Kachakachi egula ache (number likhun):"},
    "safety": {"en": "Please stop using the product and unplug it. I have recorded urgent report {ticket}. Contact us now: {contact}.",
               "bn": "দয়া করে পণ্যটি ব্যবহার বন্ধ করে প্লাগ খুলে ফেলুন। জরুরি অভিযোগ {ticket} নথিভুক্ত হয়েছে। এখনই যোগাযোগ করুন: {contact}।",
               "banglish": "Product ta use kora bondho kore plug khule felun. Joruri report {ticket} record korechi. Ekhoni jogajog korun: {contact}."},
    "sign_in": {"en": "Please sign in to see or change your orders. Or contact us: {contact}.",
                "bn": "অর্ডার দেখতে বা বদলাতে সাইন ইন করুন। অথবা যোগাযোগ করুন: {contact}।",
                "banglish": "Order dekhte ba bodlate sign in korun. Othoba jogajog korun: {contact}."},
    "setup_scope": {"en": "Note: we sell accessories only (keyboard, mouse, headphone, mouse pad, speaker, gamepad and the like), not the processor, graphics card, RAM, motherboard or monitor.",
                    "bn": "জানিয়ে রাখি: আমরা শুধু অ্যাক্সেসরিজ বিক্রি করি (কিবোর্ড, মাউস, হেডফোন, মাউস প্যাড, স্পিকার, গেমপ্যাড ইত্যাদি); প্রসেসর, গ্রাফিক্স কার্ড, র‍্যাম, মাদারবোর্ড বা মনিটর নয়।",
                    "banglish": "Janiye rakhi: amra shudhu accessories bikri kori (keyboard, mouse, headphone, mouse pad, speaker, gamepad etc.), processor, graphics card, RAM, motherboard ba monitor na."},
    "ask_budget": {"en": "What is your total budget in taka? (or say 'any')",
                   "bn": "আপনার মোট বাজেট কত টাকা? (অথবা বলুন 'যেকোনো')",
                   "banglish": "Apnar total budget koto taka? (ba bolun 'any')"},
    "ask_use": {"en": "What will you use it for: gaming or office/study? (or 'any')",
                "bn": "কী কাজে ব্যবহার করবেন: গেমিং নাকি অফিস/পড়াশোনা? (অথবা 'যেকোনো')",
                "banglish": "Ki kaje use korben: gaming naki office/study? (ba 'any')"},
    "ask_connection": {"en": "Do you prefer wireless or wired? (or 'any')",
                       "bn": "ওয়্যারলেস নাকি তারসহ (wired) চান? (অথবা 'যেকোনো')",
                       "banglish": "Wireless naki wired chan? (ba 'any')"},
    "set_title": {"en": "My suggestion for you (all in stock):", "bn": "আপনার জন্য আমার সাজেশন (সব স্টকে আছে):",
                  "banglish": "Apnar jonno amar suggestion (shob stock e ache):"},
    "set_total": {"en": "Total: {total}", "bn": "মোট: {total}", "banglish": "Total: {total}"},
    "set_left": {"en": "Budget {budget}, left over {left}.", "bn": "বাজেট {budget}, বাকি থাকবে {left}।",
                 "banglish": "Budget {budget}, baki thakbe {left}."},
    "set_dropped": {"en": "The budget is not enough to also include: {items}.", "bn": "এই বাজেটে এগুলো রাখা যায়নি: {items}।",
                    "banglish": "Ei budget e egula rakha jay ni: {items}."},
    "set_missing": {"en": "Nothing suitable is in stock for: {items}.", "bn": "এগুলোর উপযুক্ত কিছু স্টকে নেই: {items}।",
                    "banglish": "Egular upojukto kichu stock e nei: {items}."},
    "set_relaxed": {"en": "I had no match for your wireless/wired choice in: {items}, so I show another type.",
                    "bn": "এগুলোতে আপনার পছন্দের (ওয়্যারলেস/তারসহ) পণ্য নেই, তাই অন্য ধরন দেখালাম: {items}।",
                    "banglish": "Egulate apnar wireless/wired choice er product nei, tai onno type dekhalam: {items}."},
    "set_hint": {"en": "Reply a number for details. You can also say 'change mouse', 'add speaker', 'remove headphone', 'cheaper' or a new budget.",
                 "bn": "বিস্তারিত জানতে নম্বর লিখুন। বলতে পারেন 'মাউস বদলান', 'স্পিকার যোগ করুন', 'হেডফোন বাদ দিন', 'কম দামে' অথবা নতুন বাজেট।",
                 "banglish": "Details er jonno number likhun. Bolte paren 'mouse change koren', 'speaker add koren', 'headphone bad den', 'kom dame' ba notun budget."},
    "too_small": {"en": "The cheapest {item} in stock costs {price}. Please tell me a higher budget.",
                  "bn": "স্টকে থাকা সবচেয়ে কম দামের {item} {price}। বাজেট একটু বাড়িয়ে বলুন।",
                  "banglish": "Stock e shobcheye kom damer {item} {price}. Budget ektu bariye bolun."},
    "no_room": {"en": "{item} does not fit: the cheapest costs {price}, which would make the total {total}.",
                "bn": "{item} এই বাজেটে হচ্ছে না: সবচেয়ে কমটির দাম {price}, তাহলে মোট হবে {total}।",
                "banglish": "{item} ei budget e hocche na: shobcheye komtar dam {price}, tahole total hobe {total}."},
    "no_other": {"en": "I have no other {item} in stock that fits. Try a higher budget.",
                 "bn": "বাজেটের মধ্যে স্টকে আর কোনো {item} নেই। বাজেট বাড়িয়ে দেখুন।",
                 "banglish": "Budget er moddhe ar kono {item} stock e nei. Budget bariye dekhun."},
    "advice_stopped": {"en": "Okay. Ask me any time.", "bn": "ঠিক আছে। যেকোনো সময় বলবেন।", "banglish": "Thik ache. Jekono somoy bolben."},
    "several": {"en": "Here are the ones you asked about:", "bn": "আপনি যেগুলো জানতে চেয়েছেন:", "banglish": "Apni jegula jante cheyechen:"},
    "not_sold": {"en": "I could not find any {item} in our shop's list. We have keyboards, mice, mouse pads, keycaps, switches, gamepads, headphones, speakers and earbuds. For {item}, please contact us: {contact}.",
                 "bn": "আমাদের দোকানের তালিকায় {item} পাইনি। আছে কিবোর্ড, মাউস, মাউস প্যাড, কিক্যাপ, সুইচ, গেমপ্যাড, হেডফোন, স্পিকার ও ইয়ারবাড। {item} এর জন্য যোগাযোগ করুন: {contact}।",
                 "banglish": "Amader shop er list e {item} paini. Ache keyboard, mouse, mouse pad, keycaps, switch, gamepad, headphone, speaker ar earbuds. {item} er jonno jogajog korun: {contact}."},
    "not_heard": {"en": "I could not hear any words. Please try again.", "bn": "কোনো কথা শুনতে পাইনি। আবার বলুন।", "banglish": "Kono kotha shunte pai ni. Abar bolun."},
}  # fmt: skip

STATUS = {
    "processing": {"en": "being processed", "bn": "প্রস্তুত হচ্ছে", "banglish": "processing e ache"},
    "shipped": {"en": "shipped and on its way", "bn": "পাঠানো হয়েছে", "banglish": "pathano hoyeche"},
    "delivered": {"en": "delivered", "bn": "ডেলিভারি সম্পন্ন", "banglish": "deliver hoye geche"},
    "cancelled": {"en": "cancelled", "bn": "বাতিল করা হয়েছে", "banglish": "cancel kora hoyeche"},
}
_BANGLA_DIGITS = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")


def reply_language(language: str) -> str:
    return "bn" if language == "mixed" else language if language in ("bn", "en", "banglish") else "en"


def say(key: str, language: str, **values) -> str:
    return TEXT[key][reply_language(language)].format(**values)


def money(amount: float, language: str) -> str:
    text = f"৳{amount:,.0f}"
    return text.translate(_BANGLA_DIGITS) if reply_language(language) == "bn" else text


def number(value: int, language: str) -> str:
    return str(value).translate(_BANGLA_DIGITS) if reply_language(language) == "bn" else str(value)


def price_text(product: Product, language: str) -> str:
    if product.max_price_bdt and product.max_price_bdt > product.price_bdt:
        return f"{money(product.price_bdt, language)} – {money(product.max_price_bdt, language)}"
    text = money(product.price_bdt, language)
    if product.regular_price_bdt > product.price_bdt:
        text += say("was", language, price=money(product.regular_price_bdt, language))
    return text


def option_names(product: Product, in_stock_only: bool = False) -> list[str]:
    names = []
    for variation in product.variations:
        if in_stock_only and variation.in_stock is False:
            continue
        label = " / ".join(str(v).replace("-", " ") for v in variation.attributes.values() if v)
        if label and label not in names:
            names.append(label)
    return names


def product_details(product: Product, language: str, lines: int = 8) -> str:
    text = say("details", language, name=product.name, price=price_text(product, language),
               stock=say("in_stock" if product.in_stock else "out_stock", language))  # fmt: skip
    features = [l for l in product.short_description.split("\n") if l.lower().rstrip(": ") not in
                ("quick overview", "quick preview")][:lines]  # fmt: skip
    if features:  # shop descriptions are written in English
        text += "\n" + "\n".join(f"• {line}" for line in features)
    options = option_names(product, in_stock_only=True)
    if options:
        text += "\n" + say("colours", language, list=", ".join(options[:8]))
    return text


def card(product: Product) -> dict:
    """What the web page shows for a product."""
    return {
        "id": product.product_id, "name": product.name, "url": product.url,
        "price": product.price_bdt, "regular_price": product.regular_price_bdt, "in_stock": product.in_stock,
        "photo": product.photos[0].file if product.photos else None,
    }  # fmt: skip
