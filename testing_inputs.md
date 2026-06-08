# Model Test Inputs

A set of sentences to test the sentiment analysis model across different scenarios.
Each group tests a different aspect of the pipeline.

---

## Group 1 — Clear Positive (ML Only, No Emojis)
Expected mode: `ML only`
Expected result: **Positive**

```
I absolutely love this product, it changed my life
```
```
Today was the best day ever, everything went perfectly
```

---

## Group 2 — Clear Negative (ML Only, No Emojis)
Expected mode: `ML only`
Expected result: **Negative**

```
I hate this so much, worst experience of my life
```
```
This is terrible, nothing works and I am frustrated
```

---

## Group 3 — Positive with Emojis (Hybrid Mode)
Expected mode: `Hybrid`
Expected result: **Positive**

```
Just got promoted today 🎉🎊 so happy right now
```
```
I love spending time with my family ❤️ they make everything better 😊
```

---

## Group 4 — Negative with Emojis (Hybrid Mode)
Expected mode: `Hybrid`
Expected result: **Negative**

```
This service is absolutely awful 😡 I want a refund 😤
```
```
Nobody cares about me 😭 feeling so alone and sad 💔
```

---

## Group 5 — Tricky / Ambiguous Cases
These are interesting edge cases — observe the score and mode carefully.

```
I am so done 😂😂😂
```
> 😂 is ambiguous in the CSV (score ~0.22) — could be sarcasm or genuine laughter.
> The emoji score may not shift the result much. Watch what ML decides.

```
Not bad I guess 😊
```
> Mixed words ("not bad") but positive emoji — does the hybrid help push it positive?

```
I cannot believe this happened 😱
```
> 😱 can be surprise or fear — ambiguous emoji, no clear tag.

---

## Group 6 — Emoji-Only Sentences (Pure Emoji Test)
These test whether the emoji CSV score alone can drive the prediction.

```
😍❤️😊
```
> All strongly positive emojis — expected: **Positive** (Hybrid mode, high emoji score)

```
😡😭💔
```
> All strongly negative emojis — expected: **Negative** (Hybrid mode, low emoji score)

```
😂😂😂
```
> Ambiguous emoji — expected: uncertain result, low emoji influence

---

## What to Observe in the GUI Output

| Field | What it tells you |
|---|---|
| `Mode: ML only` | No emojis found in the input |
| `Mode: Hybrid` | Emojis detected — CSV score blended in |
| `Score: 0.81` | Above 0.5 = Positive, below 0.5 = Negative |
| `Cleaned: ...` | Shows what the model actually read after preprocessing |
