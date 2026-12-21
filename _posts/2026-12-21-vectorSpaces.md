---
title: "Vector, Vector Spaces"
date: 2026-12-021 16:06:00 +0900
categories: [Math, Linear-Algebra, Vector-spaces,]
tags: [math, linear-algebra] 
math: true
---

# Vector, Vector Spaces

## 정의 
**벡터(Vector)** 란 크기와 방향을 가지고 있는 물리량이고, 
**벡터 공간(Vector Spaces)** 이란 체 $F~(\mathbb{R}, \mathbb{C}, \cdots)$ 위의 공집합이 아닌 집합 $V$(벡터) 에 대해 벡터 덧셈($+$)과 스칼라 곱셈($\cdot$)이 정의되어 있고, 이 두연산이 다음의 8개의 공리를 만족할 때의 공리적 구조 $(V, F, +, \cdot)$ 를 벡터 공간이라고 한다. 

임의의 벡터 $u, v, w \in V$ 와 스칼라 $a, b \in F$ 에 대해 8가지 공리는 다음과 같다. 
- $(u + v) + w = u + (v + w)$
- $u + v = v + u$
- $u + 0 = u$ 를 만족하는 영벡터 $0 \in V$ 가 존재
- $u + (-u) = 0$ 를 만족하는 $-u \in V$ 가 존재
- $a(bu) = (ab)u$
- $1 \cdot u = u$
- $a(u + v) = au + av$
- $(a + b)u = au + bu$

## 이개 뭔소리냐

일단 먼저 벡터는 무언인가, 크기와 방향을 가지고 있는 물리량이다. 아 물리 하기 싫다고, 그냥 단순히 생각하면 코드짤 때 사용한 적이 한번씩은 있는 배열이라고 생각하면 된다. 

$$
\begin{bmatrix}
1 \\ 2
\end{bmatrix}
$$

요런거 말이다. 근데 이를 시각화한다면, 다음과 같이 2차원 그래프 내의 $(1, 2)$ 좌표를 가리키는 원점에서 뻗어나오는 화살표로 이해할 수 있다.  

<video controls autoplay loop muted playsinline style="max-width: 100%; border-radius: 8px;">
    <source src="https://imgur.com/wRxce89.mp4" type="video/mp4">
</video>

요걸 벡터라고 한다. 딱 요렇게 보니 화살표의 길이가 해당 벡터의 크기가 되고, 화살표가 가리키는 방향이 벡터의 방향이 됨을 어렵지 않게 알 수 있따.  

자 그래서 벡터 공간이란 무엇이냐, 솔직히 딱 뭐다 라고 표현하기는 진짜 거시기한데, 간단하게 말하면 벡터들이 정의되고, 그 안에서 합과 스칼라곱을 해도 규칙이 유지되는 공간을 의미한다. 예를 들어.. 실수 집합 $\mathbb{R}^{1}$ 요걸 생각해보자. 요기에 속할 수 있는 벡터들은 $1, 2, 1.1111, \cdots$ 처럼 실수들로, 다음과 같이 1차원 그래프로 나타낼 수 있다. 

<video controls autoplay loop muted playsinline style="max-width: 100%; border-radius: 8px;">
    <source src="https://imgur.com/0eFhgFE.mp4" type="video/mp4">
</video>


2차원 실수 집합 $\mathbb{R}^{2}$ 에 대한 예시도 들 수 있다. (여기서 1창원 2차원 요런건.. 일단 지금은 저 벡터를 구성하는 요소들의 개수로 생각만 하자)

<video controls autoplay loop muted playsinline style="max-width: 100%; border-radius: 8px;">
    <source src="https://imgur.com/DWjxqM0.mp4" type="video/mp4">
</video>

아 3차원은 코드짜기 귀찮아서 생략하겠다. 아무튼 위와 같이 $\mathbb{R}^{1}, \mathbb{R}^{2}, \mathbb{R}^{3}, \cdots, \mathbb{R}^{n}$ 그래프(공간) 자체, 요런걸 벡터 공간의 예시로 생각할 수 있다.  

이러한 벡터공간은 벡터 차원에서뿐만 아니라, 행렬, 함수 등 저 8가지 공리만 만족하면 어떤 형태든 다 벡터공간이라고 한다 !! 

## Subspace

**부분공간 (Subspace)** 란 앞서 설명한 벡터 공간의 부분집합이며 같은 연산으로 벡터공간을 이루는 경우를 말한다. 즉, 부모인 벡터공간과 다른 덧셈과 스칼라곱을 새로 정의한다면, 이는 부분공간이라고 부를 수 없다. 

벡터공간 $\mathbb{R}^{3}$ 의 부분공간으로는 $\mathbb{R}^{1}, \mathbb{R}^{2}$ 요런걸 예시로 들 수 있다.  

단순히 벡터공간의 부분집합(Subset)이라고 이해하면 안되는데, 예를 들어 xy 그래프의 부분집합으로는 1사분면 공간 ($x \geq 0, y \geq 0$)을 예시로 들 수 있는데, 이는 부분 공간이라고 할 수 없다. 왜냐하면 예를 들어 음수의 스칼라 $-2$ 를 이에 속하는 벡터 $(1, 1)$ 에 곱하였을 때, $(-2, -2)$ 로 1사분면에 해당하지 않기 때문이다.  



## 아 예제 가져와

### 실수 벡터 공간

$$
V = \mathbb{R}^{2} = \left\{\begin{bmatrix}
    x \\ y
\end{bmatrix} \vert x, y \in \mathbb{R} \right\}
$$

이에 속하는 두 벡터들 다음과 같이 정의해보자. 

$$
A = \begin{bmatrix}
    1 \\ 2
\end{bmatrix}, B = \begin{bmatrix}
    3 \\ 1
\end{bmatrix}
$$

이에 대해 벡터 덧셈을 수행하면, 

$$
A + B = \begin{bmatrix}
    4 \\ 3
\end{bmatrix} \in \mathbb{R}^{2}
$$

스칼라 곱을 수행하면,

$$
2a = \begin{bmatrix}
    2 \\ 4
\end{bmatrix} \in \mathbb{R}^{2}
$$

<video controls autoplay loop muted playsinline style="max-width: 100%; border-radius: 8px;">
    <source src="https://imgur.com/699YEis.mp4" type="video/mp4">
</video>

즉, 어떤 두 벡터를 더하거나 임의의 실수 곱을 하더라도 항상 $\mathbb{R}^{2}$ 에 속한다. 
따라서 !!! $\mathbb{R}^{2}$ 는 벡터 공간이다. 

### 실수의 부분 공간

다음 집합을 생각해보자. 

$$
W = \left\{ \begin{bmatrix}
    x \\ y
\end{bmatrix} \in \mathbb{R}^{2} \vert y = 2x\right\}
$$

이는 2차원 평면에 존재하는 원점을 지나는 직선이다.  

이제 마찬가지로 두 벡터를 정의하자.

$$
A = \begin{bmatrix}
    1 \\ 2
\end{bmatrix}, B = \begin{bmatrix}
    2 \\ 4
\end{bmatrix}
$$

두 벡터의 합은 

$$
A + b \begin{Bmatrix}
    3 \\ 6
\end{Bmatrix}
$$

임의의 스칼라 $a$ 에 대해서,

$$
aA = \begin{bmatrix}
    a \\ 2a
\end{bmatrix}
$$

<video controls autoplay loop muted playsinline style="max-width: 100%; border-radius: 8px;">
    <source src="https://imgur.com/qFGEsJf.mp4" type="video/mp4">
</video>

위처럼 난리 부르스를 쳐도 여전히 $W$ 에 속하므로, $W$ 는 $\mathbb{R}^{2}$ 의 부분공간이라고 할 수 있다. 

### 부분 공간이 아닌 경우

요번에는 살짝 바꿔서 다음과 같은 집합을 생각해보자.

$$
W = \left\{\begin{bmatrix}
    x \\ y
\end{bmatrix} \in \mathbb{R}^{2} \vert y = 2x + 1\right\}
$$

요건 단순히 앞선 예제의 직선에 $+1$ 만 수행한 원점을 지나지 않는 직선이다. 

단순히 여기선, $(0,0)$ 이 정의되지 않기 때문에, 즉, 영벡터가 존재하지 않기 때문에, 벡터공간 $\mathbb{R}^{2}$ 의 공리를 만족하지 않아 부분공간이라고 할 수 없다.  

즉, 영벡터 $0$ 은 모든 부분공간에 속해야 한다고 볼 수 있다.  

### 연립방정식으로 정의된 부분 공간

다음을 생각해보자. 

$$
W = \left\{\begin{bmatrix}
    x \\ y \\ z
\end{bmatrix} \in \mathbb{R}^{3} \vert x + y + z = 0 \right\}
$$

요런 공간에 대해선, $z = -x -y$ 로 표기할 수 있는데, 그러면 $(x, y, z)$ 를 다음과 같이 나타낼 수 있다. 

$$
\begin{bmatrix}
    x \\ y \\ z
\end{bmatrix} = x\begin{bmatrix}
    1 \\ 0 \\ -1
\end{bmatrix} + y\begin{bmatrix}
    0 \\ 1 \\ -1
\end{bmatrix}
$$

즉 해당 공간 $W$ 는 저 두 벡터의 선형 결합으로 표현되는 $\mathbb{R}^{3}$ 의 부분 공간이다. 

<video controls autoplay loop muted playsinline style="max-width: 100%; border-radius: 8px;">
    <source src="https://imgur.com/WDAz4ZT.mp4" type="video/mp4">
</video>

이는 해당 행렬의 열공간과 같다.

$$
\begin{bmatrix}
    1 & 0 \\
    0 & 1 \\
    -1 & -1
\end{bmatrix}
$$

즉,부분공간은 단순한 직선이나 평면 뿐만 아니라, 여러 벡터들의 선형결합으로 표현될 수 있다는 것이다. 아무튼 열공간이니 뭐니 이는 나중으로 제치자. 
