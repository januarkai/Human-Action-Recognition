# Simple Explanation of ActNetFormer

This file gives a simple, clear explanation of the model architecture and training strategy described in `references/ActNetFormer.pdf`.

---

## 1. What problem is ActNetFormer trying to solve?

ActNetFormer is designed for **semi-supervised action recognition in videos**.

That means:

- we have a small amount of **labeled video**,
- a large amount of **unlabeled video**,
- and we want the model to learn from both.

The task is to predict the action in a video, such as:

- basketball dunk,
- swimming,
- horse riding,
- playing guitar.

The main idea of the paper is:

> Use **two different kinds of models** so they can teach each other.

---

## 2. Big Idea in One Sentence

ActNetFormer combines a **3D CNN** and a **Transformer** so that:

- the CNN learns **local motion and appearance**,
- the Transformer learns **global relationships across frames**,
- and both models improve each other during training.

---

## 3. The Two Parts of the Architecture

ActNetFormer has two networks:

| Part | Model type | Job |
|---|---|---|
| **Primary model** | 3D-ResNet | Learn local spatio-temporal patterns |
| **Auxiliary model** | ViT-Small | Learn long-range global video relationships |

You can think of them like this:

- The **3D-ResNet** is good at seeing short motion patterns and local details.
- The **ViT-Small** is good at understanding the whole video more globally.

Because they think differently, one model can correct the mistakes of the other.

---

## 4. Why use two different models?

If we use two very similar models, they tend to make similar mistakes.

ActNetFormer uses two very different models on purpose:

- **CNN branch**: strong at local motion, texture, shape, short-term changes
- **Transformer branch**: strong at long-range dependency, global context, frame-to-frame relationships

This difference is important because the paper wants the two branches to give **complementary information**.

In simple words:

- the CNN notices small motion details,
- the Transformer notices the bigger story of the video.

---

## 5. Architecture Flow

Below is the simplest way to think about the full model:

```text
                Input video clip
                       |
        ---------------------------------
        |                               |
        v                               v
   3D-ResNet branch                ViT-S branch
   (primary model)               (auxiliary model)
        |                               |
        v                               v
   class prediction                 class prediction
        |                               |
        --------- teach each other ------
                       |
                       v
              better semi-supervised learning
```

The important part is not only that both models make predictions.

The important part is that during training:

- each model gives pseudo-labels to the other,
- and their features are also aligned using contrastive learning.

---

## 6. Simple Explanation of the Primary Model

The **primary model** is a **3D-ResNet**.

### What does a 3D-ResNet do?

A normal 2D CNN looks at one image.

A **3D CNN** looks at:

- height,
- width,
- and time.

So instead of only seeing a frame, it sees a short block of frames together.

That helps it capture things like:

- a hand moving,
- a ball flying,
- a person jumping.

### Why the paper uses it

The paper uses the 3D-ResNet because it is strong at:

- short-term motion,
- local visual structure,
- detailed spatio-temporal patterns.

So this branch acts like the model that is good at **fine motion details**.

---

## 7. Simple Explanation of the Auxiliary Model

The **auxiliary model** is a **Vision Transformer Small (ViT-S)** adapted for video.

### What does a Transformer do here?

The Transformer splits frames into patches and learns relationships between them.

That means it can connect information like:

- what happens in frame 1,
- what changes in frame 4,
- what the whole motion means by frame 8.

### Why the paper uses it

The Transformer is good at:

- long-range dependencies,
- global context,
- overall video understanding.

So this branch acts like the model that sees the **big picture**.

---

## 8. Why the Paper Calls It a Hybrid Method

It is called a hybrid method because it mixes:

- **ResNet-style convolutional learning**,
- **Transformer-style attention learning**.

The paper is not saying one is better than the other.

It is saying:

> each one is good at something different, so combine both during training.

---

## 9. Training Strategy in Plain Language

The training strategy is the heart of the paper.

The paper uses both:

- **labeled videos**, and
- **unlabeled videos**.

For each training step, ActNetFormer does three things:

1. Learn from the labeled data normally.
2. Use one model to create pseudo-labels for the other model on unlabeled data.
3. Force the two models to produce similar features for the same video.

That gives three kinds of learning signals.

---

## 10. Part 1: Supervised Learning on Labeled Videos

This is the easiest part.

For a labeled video:

- send the video to the 3D-ResNet,
- send the video to the ViT-S,
- compare both predictions with the true class label.

This is just standard classification learning.

So both branches learn from the small labeled set.

---

## 11. Part 2: Cross-Architecture Pseudo-Labeling

This is the most important semi-supervised idea in the paper.

### What happens?

For an unlabeled video:

1. Make a **weakly augmented** version.
2. Make a **strongly augmented** version.
3. Let one model predict on the weak version.
4. Use that prediction as a pseudo-label.
5. Train the other model to match that pseudo-label on the strong version.

Then do the same thing in the opposite direction.

So:

- the Transformer teaches the ResNet,
- the ResNet teaches the Transformer.

### Why this is useful

If one branch is more confident on a sample, it can guide the other branch.

Because the branches are different, their mistakes are not identical.

That is why this cross-teaching idea is stronger than just self-training with one model alone.

---

## 12. Part 3: Contrastive Learning Between the Two Models

The paper also adds a contrastive loss.

### Simple meaning

For the **same video**:

- the feature from the CNN branch,
- and the feature from the Transformer branch,

should be close to each other.

For **different videos**:

- their features should be farther apart.

### Why this helps

This makes both models build a more consistent understanding of the same action.

So even though they are different architectures, they are pushed to agree on the important meaning of the video.

---

## 13. Full Training Flow, Step by Step

```text
1. Take a labeled video clip
   -> send to ResNet and ViT
   -> compute normal classification loss

2. Take an unlabeled video clip
   -> make a weak version
   -> make a strong version

3. Use weak version
   -> ResNet predicts pseudo-label for ViT
   -> ViT predicts pseudo-label for ResNet

4. Use strong version
   -> train each branch to match the pseudo-label from the other branch

5. Compare the feature vectors from both branches
   -> same video should give similar features
   -> different videos should give different features

6. Add all losses together
   -> supervised loss
   -> pseudo-label loss
   -> contrastive loss
```

That is the core ActNetFormer training idea.

---

## 14. What Are Weak and Strong Augmentations?

The paper uses two versions of the same unlabeled video.

### Weak augmentation

This is a mild change, for example:

- resize,
- crop,
- flip.

The goal is to keep the video easy enough so the model can make a reliable prediction.

### Strong augmentation

This is a harder version, for example:

- stronger crop,
- stronger color or spatial changes,
- AutoAugment-style operations.

The goal is to make the student model robust.

So the paper is basically saying:

> If a model is confident on the easy version, the other model should still get the same answer on the hard version.

---

## 15. Why the Two Models Can Learn Better Than One

Here is the intuition in very simple words:

- one model is good at local motion,
- one model is good at global reasoning,
- unlabeled videos contain a lot of useful information,
- each model gives extra supervision to the other.

So the model does not depend only on the small labeled set.

It also learns from:

- confidence on unlabeled samples,
- agreement between two architectures,
- feature-level consistency.

---

## 16. What Happens at Test Time?

During training, both branches are used.

At test time, the system is simpler.

The main prediction comes from the **primary model**, which is the 3D-ResNet branch.

So the auxiliary Transformer is mainly there to help training.

This is useful because it improves learning without forcing a very heavy two-model inference setup.

---

## 17. Simple Summary of the Losses

ActNetFormer uses three losses:

| Loss | Simple meaning |
|---|---|
| **Supervised loss** | Learn from the true labels |
| **Pseudo-label loss** | Learn from the other model on unlabeled data |
| **Contrastive loss** | Make both models produce similar features for the same video |

In simple words:

- supervised loss says: **follow the real labels**
- pseudo-label loss says: **learn from the other branch**
- contrastive loss says: **understand the same video in a similar way**

---

## 18. The Main Strength of the Paper

The biggest strength of ActNetFormer is not only the architecture.

It is the **combination** of:

- CNN branch,
- Transformer branch,
- cross-teaching,
- and contrastive alignment.

The paper's idea is smart because it uses **architectural diversity** as a learning advantage.

Instead of asking one model to do everything, it lets two different models cooperate.

---

## 19. One-Line Memory Version

If you want to remember ActNetFormer in one sentence:

> ActNetFormer trains a 3D CNN and a Transformer together, lets them teach each other on unlabeled videos, and aligns their features so both become better at action recognition.

---

## 20. Very Short Recap

- **Problem**: too few labeled videos
- **Solution**: use two different models together
- **CNN branch**: local motion and detail
- **Transformer branch**: global video understanding
- **Training trick**: they give pseudo-labels to each other
- **Extra trick**: contrastive loss makes their features agree
- **Result**: better semi-supervised video recognition
