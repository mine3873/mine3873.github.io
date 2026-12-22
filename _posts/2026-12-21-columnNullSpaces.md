---
title: "Column, Null spaces"
date: 2026-12-22 16:06:00 +0900
categories: [Math, Linear-Algebra, Vector-spaces]
tags: [math, linear_algebra] 
math: true
---

# Column spaces

## 정의 

**열공간 (Column space)** 이란, 임의의 $m \times n$ 행렬 $A$ 의 열들의 선형결합으로 나타낼 수 있는 벡터 공간을 의미한다. 이는 $C(A) \subseteq \mathbb{R}^{m}$ 로 표기한다.  

## 이게 뭔소리인데

그러니까 $m \times n$ 행렬 $A$ 가 주어졌다고 하자. 여기서 $a_{i} \in \mathbb{R}^{m}$ 을 행렬 $A$ 의 각 열이라고 하였을 때, 이러한 열공간은 이러한 벡터들 $a_{i}$ 의 선형결합으로 표현되는 $\mathbb{R}^{m}$ 의 부분공간이며, 이러한 부분공간에 속하는 임의의 벡터는 임의의 스칼라 $c_{i}$ 에 대해 $\sum_{i} c_{i}a_{i}$ 로 표현될 수 있다. 

다음 행렬을 예시로 들자. 

$$
A = \begin{bmatrix}
    1 & 0 \\ 0 & 1 \\ -1 & -1
\end{bmatrix}, a_{1} = \begin{bmatrix}
    1 \\ 0 \\ -1
\end{bmatrix}, a_{2} = \begin{bmatrix}
    0 \\ 1 \\ -1
\end{bmatrix}
$$

$$
C(A) = \{c_{1}a_{1} + c_{2}a_{2} \vert c_{1}, c_{2} \in \mathbb{R}\} = \left\{ \begin{bmatrix}
    x \\ y \\ z
\end{bmatrix} \in \mathbb{R}^{3} \mid x + y + z = 0\right\}
$$

<video controls autoplay loop muted playsinline style="max-width: 100%; border-radius: 8px;">
    <source src="https://imgur.com/BB8Dy40.mp4" type="video/mp4">
</video>

## 성질

이러한 열공간을 고려하였을 때, 다음을 도출할 수 있다. 

> 선형방정식 $Ax = b$ 에 대해서, $Ax$ 는  $a_1, a_2, \cdots$ 을 행렬 $A$ 의 각 열, $x_1, x_2, \cdots$ 을 벡터 $x$ 의 각 행들이라고 하였을 때, 다음과 같이 열공간의 형태로 나타낼 수 있다. $$Ax = \begin{bmatrix}a_1 & a_2 & \cdots \end{bmatrix}\begin{bmatrix}x_1 \\ x_2 \\ \vdots \end{bmatrix} = a_1x_1 + a_2x_2 + \cdots = C(A)$$ 즉, 선형방정식 $Ax=b$ 의 해가 존재하기 위해서는, 벡터 $b$ 가 $Ax$ 에 의해 생성되는 후보들 중 하나여야 한다. 즉, 행렬 $A$ 의 열공간 $C(A)$ 에 포함되어야 한다.

> 임의의 행렬 $A$ 에 대해서, $b$, $b'$ 이 열공간 $C(A)$ 에 포함된다고 하자. 즉, $Ax = b$, $Ax' = b'$ 이 되도록 하는 $x, x'$ 이 존재한다. 이 경우, $A(x + x') = b + b'$ 으로, $b + b'$ 또한 행렬 $A$ 의 선형 결합으로 나타낼 수 있다. 다시 말해서, $b, b'$ 도 $A$ 의 열공간 $C(A)$ 에 포함된다. 

> 마찬가지로, $Ax = b$ 에 대해서, 임의의 스칼라 $c$ 가 주어졌을 때, $A(cx) = cb$ 를 만족하므로, $b$ 가 $A$ 의 열공간에 포함되면, $b$ 의 스칼라 곱 $cb$ 도 $A$ 의 열공간에 포함된다. 

> 임의의 $m \times n$ 행렬 $A$ 에 대해 $A^{-1}$ 이 존재하면, 이 행렬의 열공간은 $R^{m}$ 자체가 된다. 

## 예제 

### 항등 행렬 $I$ 

$3 \times 3$ 항등행렬 $I$ 에 대해, 열공간은 다음과 같이 나타낼 수 있다. 

$$
\begin{bmatrix}
    1 \\
    & 1 \\
    & & 1
\end{bmatrix}\begin{bmatrix}
    x_1 \\ x_2 \\ x_3
\end{bmatrix} = \begin{bmatrix}
    1 \\ 0 \\ 0
\end{bmatrix}x_1 + \begin{bmatrix}
    0 \\ 1 \\ 0
\end{bmatrix}x_2 + \begin{bmatrix}
    0 \\ 0 \\ 1
\end{bmatrix}x_3 = \begin{bmatrix}
    x_1 \\ x_2 \\ x_3
\end{bmatrix} 
$$

즉, 이 경우, $3 \times 3$ 항등행렬 $I$ 의 열공간 $C(A)$ 는 $\mathbb{R}^{3}$ 와 같다. 

### 행렬 예시 아무거나1

다음 행렬을 생각해보자. 

$$
A = \begin{bmatrix}
    1 & -1 \\ 0 & 0
\end{bmatrix}
$$

이 경우, 각 열의 선형결합은 다음과 같이 나타낼 수 있다. 

$$
\begin{bmatrix}
    1 & -1 \\ 0 & 0
\end{bmatrix}x = \begin{bmatrix}
    1 & -1 \\ 0 & 0
\end{bmatrix}\begin{bmatrix}
    x_1 \\ x_2
\end{bmatrix} = \begin{bmatrix}
    x_1 - x_2 \\ 0
\end{bmatrix} = \begin{bmatrix}
    c \\ 0
\end{bmatrix}
$$

최종적으로, 임의의 실수 $c$ 에 대해 아무튼 저런 형태로 나타낼 수 있다. 즉, 해당 행렬의 열공간은 xy 평면 상에서 $y=0$ 인, $x$ 축 직선이 열공간이 된다라는 것을 알 수 있다. 물론 이는 $\mathbb{R}^{2}$ 의 부분공간이 된다.  

<video controls autoplay loop muted playsinline style="max-width: 100%; border-radius: 8px;">
    <source src="https://imgur.com/QqYp0Bx.mp4" type="video/mp4">
</video>

### 행렬 예시 아무거나2

다음 행렬도 생각해보자. 

$$
A = \begin{bmatrix}
    0 & 0 & 3 \\ 1 & 2 & 3
\end{bmatrix}
$$

이도 마찬가지로 각 열의 선형결합을 다음과 같이 나타낼 수 있다. 

$$
\begin{bmatrix}
    0 & 0 & 3 \\ 1 & 2 & 3
\end{bmatrix}\begin{bmatrix}
    x_1 \\ x_2 \\ x_3
\end{bmatrix} = \begin{bmatrix}
    3x_3 \\ x_1 + 2x_2 + 3x_3
\end{bmatrix}
$$

이 경우, 저 선형결합의 형태로, $(x_1, x_2, x_3)$ 에 알맞게 값을 대입하여 $xy$ 평면의 모든 좌표를 나타낼 수 있으므로, 해당 행렬의 열공간은 $\mathbb{R}^{2}$ 가 된다. 

<video controls autoplay loop muted playsinline style="max-width: 100%; border-radius: 8px;">
    <source src="https://imgur.com/fyVrJRS.mp4" type="video/mp4">
</video>

# Nullspace 

## 정의

**영공간 (Nullspace)** 란 임의의 $m \times n$ 행렬 $A$ 가 주어졌을 때, $Ax = 0$ 을 만족하는 벡터 $x$ 로 구성된 공간으로, $N(A) \subseteq \mathbb{R}^{n}$ 으로 표기한다. 

## 이게 뭔소리냐

다음과 같은 행렬이 있고 하자. 

$$
A = \begin{bmatrix}
    1 & 1 & 1
\end{bmatrix}
$$

이에 대해 다음을 만족하는 $x$ 의 집합을 영공간이라고 한다. 

$$
Ax = 0 \implies \begin{bmatrix}
    1 & 1 & 1
\end{bmatrix}\begin{bmatrix}
    x \\ y \\ z
\end{bmatrix} = 0
$$

즉, $x + y + z = 0$ 이 되게끔 하는 $(x,y,z)$ 의 집합이 영공간이 되는 것이다. 

<video controls autoplay loop muted playsinline style="max-width: 100%; border-radius: 8px;">
    <source src="https://imgur.com/wXm2UmM.mp4" type="video/mp4">
</video>

## 성질 

> 열공간과 마찬가지로, 임의의 행렬 $A$ 에 대해서, 영공간 $N(A)$ 에 포함되는 $x, x'$ 에 따라 $Ax = 0$, $Ax' = 0$ 을 만족한다고 하자. 그러면 $A(x + x') = 0 + 0$ 으로, $x + x'$ 또한 행렬 $A$ 의 영공간에 포함된다. 

> 동일하게 임의의 스칼라 $c$ 에 대해, $A(cx) = c \cdot 0 = 0$ 이므로, 행렬 $A$ 의 영공간에 속하는 $x$ 에 임의의 스칼라 곱을 취한 $cx$ 도 행렬 $A$ 의 영공간에 포함된다.  

> 임의의 행렬 $A$ 에 대해, $A^{-1}$ 이 존재할 경우, $Ax = 0$ 을 만족하는 벡터는 $x = 0$ 이 유일하다. $A^{-1}Ax = A^{-1} \cdot 0$ 으로 나타낼 수 있는데, 아 왜그러느냐? 는 후에 차차 알아가자. 지금은 아 그렇구나 정도로 넘어간다. 

## 아 예제는 생략하겠다. 

정말 생랼하겠다. 

# 요 두개가 어떤 관련이 있는가

다시 정리하면, 선형 방정식 $Ax = b$ 의 해가 존재하기 위해선, $b$ 가 $A$ 의 열공간 $C(A)$ 에 포함되어야 하고, $Ax = 0$ 을 만족하는 $x$ 의 집합을 $A$ 의 영공간 $N(A)$ 라고 했었다. 요 두개가 뭔 상관이냐, 일단 두 선형 방정식의 해 $x$ 를 명확히 별개로 두기 위해, 각각 $x_p, x_n$ 으로 표기하여 다음과 같이 나타낸다. 

$$
Ax_p = b \qquad Ax_n = 0
$$

...가만 생각해보니, 이 두 식을 더하면 다음과 같이 나타낼 수 있다.

$$
Ax_p + Ax_n = b + 0 \implies A(x_p + x_n) = b
$$

즉, $Ax = b$ 의 형태가 된다. 이러한 해 $x_p + x_n$ 을 **완전해(Complete solution)** 라고 한다. 

... $Ax_p = b$ 랑 진심으로 뭐가 다름? 이라고 할 수 있는데, 여기서 $Ax_p = b$ 를 성립하게끔 하는 임의의 $x$ 값, 즉, $x_p$ 를 **특수해(Particular solution)** 라고 한다. 아 뭔 특수해가 뭔데, 간단히 말하면 그냥 우연찮게 저 선형 방정식 $Ax = b$ 가 성립하게끔 하는 $x$ 값을 하나 찾은거라고 생각하면 된다.  

그래서 위에서 말하는게 뭐냐. $Ax_n = 0$ 이 되게끔 하는 $x_n$ 값들, 즉 $A$ 의 영공간 $N(A)$ 를 알게되면, 저 특수해, 특정한 지점 $x_p$ 에 이러한 영공간에 포함된 $x_n$ 을 더해줌으로써, $Ax =b$ 를 만족하는 다른 $x$ 들을 찾을 수 있는 것이다.  

아 숫자로 간단히 설명하면, $Ax_p = b$ 의 해 $x_p=1$ 을 하나 찾았다. 근데 여기서 $Ax_n = 0$ 를 만족하는 $x_n = 3, 4, 5$ 를 찾았을 때, $Ax = b$ 의 해는 앞서 찾은 $x_p = 1$ 뿐만 아니라, $x_p + x_n = 4, 5, 6$ 요것도 찾을 수 있는 것이다. 

<video controls autoplay loop muted playsinline style="max-width: 100%; border-radius: 8px;">
    <source src="https://imgur.com/vAYiHqO.mp4" type="video/mp4">
</video>