# Reply model

Base: Qwen/Qwen2.5-1.5B-Instruct in 4-bit, LoRA rank 16. Training examples: 4800; test: 240 on products never seen in training. Peak GPU memory in training: 6.6 GB.

| model | language | n | passes fact check | adds unsupported fact | wrong script | ROUGE-L |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct, untrained | all | 240 | 0.237 | 0.233 | 0.013 | 0.196 |
| Qwen2.5-1.5B-Instruct, untrained | bn | 80 | 0.062 | 0.375 | 0.037 | 0.118 |
| Qwen2.5-1.5B-Instruct, untrained | en | 80 | 0.362 | 0.163 | 0.000 | 0.309 |
| Qwen2.5-1.5B-Instruct, untrained | banglish | 80 | 0.287 | 0.163 | 0.000 | 0.163 |
| fine-tuned (QLoRA) | all | 240 | 1.000 | 0.000 | 0.000 | 0.735 |
| fine-tuned (QLoRA) | bn | 80 | 1.000 | 0.000 | 0.000 | 0.721 |
| fine-tuned (QLoRA) | en | 80 | 1.000 | 0.000 | 0.000 | 0.732 |
| fine-tuned (QLoRA) | banglish | 80 | 1.000 | 0.000 | 0.000 | 0.753 |

## Examples: Qwen2.5-1.5B-Instruct, untrained

- facts: 'Fantech Nova Pro WGP14V2 Wireless Multi-Platform Gamepad costs ৳3,850 (regular price ৳3,950). It is in stock.'
  reply: 'The Fantech Nova Pro WGP14V2 Wireless Multi-Platform Gamepad costs ৳3,850. It is currently in stock.'
- facts: 'Dhakar baire delivery charge ৳100. Sadharon delivery somoy 3 din.'
  reply: "Sorry for any inconvenience, but we don't have a Dhaka delivery option at the moment. We'll update you once we get that service available again. For now, please choose from our other options or consider an alternative location. Thank you for understanding."
- facts: 'সব পণ্যে ১ বছরের ওয়ারেন্টি আছে।'
  reply: 'আমি তুমি মাউসপ্যাড নষ্ট হলেও ওয়ারেন্টি পাবে। এটা চমৎকার অনুচ্ছেদ থাকে।\n\nতাই খুবই ভালো! আমি দিনের শেষ পর্যন্ত তোমার জন্য সব পণ্যের ওয়ারেন্টি আছে।\n\nএখন আমা�'
- facts: 'GravaStar Mercury K98 Pro\nIt is currently out of stock.'
  reply: "I'm sorry, but we don't have the Aula F75 Pro at this time. Is there anything else I can help with?"
- facts: 'Delivery charge Dhakar vitore ৳60, baire ৳150. Somoy 2 din.'
  reply: 'The shipping cost is Dhaka Vitol ৳60 for your order. Please note that there will be an additional charge of ৳150 for delivery to Somoy after two days.'
- facts: 'ঢাকার ভিতরে ডেলিভারি চার্জ ৳১৭০, সময় ২ দিন।'
  reply: 'আপনার বিশেষত্ব হলেন না, অন্যদের মধ্যে এই ফাইট থাকবে। ডেলিভারি চার্জ খুব বড় ছিল। আপনার প্লিজ করেছেন না। আমাদের ডেলিভারি চার্জ খুব বেশি নয়। আপনার প্লিজ করে �'

## Examples: fine-tuned (QLoRA)

- facts: 'Fantech Nova Pro WGP14V2 Wireless Multi-Platform Gamepad costs ৳3,850 (regular price ৳3,950). It is in stock.'
  reply: 'Thanks for asking. The price of Fantech Nova Pro WGP14V2 Wireless Multi-Platform Gamepad is ৳3,850 (regular price ৳3,950). It is in stock. Thank you!'
- facts: 'Dhakar baire delivery charge ৳100. Sadharon delivery somoy 3 din.'
  reply: 'Obosshoi! Dhakar baire charge ৳100. Sadharonoto 3 dine pouchay. Aro proshno thakle bolun.'
- facts: 'সব পণ্যে ১ বছরের ওয়ারেন্টি আছে।'
  reply: 'জি, বলছি। প্রতিটি পণ্যে পাচ্ছেন ১ বছরের ওয়ারেন্টি। আরও প্রশ্ন থাকলে বলুন।'
- facts: 'GravaStar Mercury K98 Pro\nIt is currently out of stock.'
  reply: 'Sure! I checked GravaStar Mercury K98 Pro. It is currently out of stock. Let me know if you have more questions.'
- facts: 'Delivery charge Dhakar vitore ৳60, baire ৳150. Somoy 2 din.'
  reply: 'Ji, bolchi. Dhakar vitore ৳60, baire ৳150, somoy 2 din. Aro proshno thakle bolun.'
- facts: 'ঢাকার ভিতরে ডেলিভারি চার্জ ৳১৭০, সময় ২ দিন।'
  reply: 'জি, বলছি। ঢাকার ভিতরে চার্জ ৳১৭০, পৌঁছাবে ২ দিনে। আরও প্রশ্ন থাকলে বলুন।'

## How to read this

- Target replies were written by the developer from templates, so ROUGE-L favours the fine-tuned model.
- A reply that fails the fact check is never sent; the assistant uses the template reply.
- No human rated the replies. Do that before relying on the model's Bangla.
