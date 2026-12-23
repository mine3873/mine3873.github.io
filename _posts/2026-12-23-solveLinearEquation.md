---
title: "Solve Linear Equations"
date: 2026-12-23 14:06:00 +0900
categories: [Math, Linear-Algebra, Vector-spaces]
tags: [math, linear_algebra] 
math: true
---

# Solve Linear Equations

## Gaussian Elimination

### 정의 

**가우스 소거법 (Gaussian Elimination)** 이란, 임의의 행렬 $A$ 에 대해, $Ax = b$ 를 풀기 쉽게 나타내기 위해 행렬을 **상삼각 행렬(Upper Triangle matrix)** 또는 **사다라꼴 행렬 (Echolen matrix)** 형태로 바꾸어 해를 구하는 알고리즘이다. 

### 이게 뭔 소리냐

자자 다시 학창 시절을 떠올려 아래와 같은 연립 방정식을 푸는 과정을 생각해보자. 

$$
\begin{matrix}
    x + 2y = 3 \\
    2x + 3y = 4
\end{matrix}
$$

일단 요걸 풀라면 먼저 한개의 미지수에 대한 식으로 나타내야 한다. 때문에, 예를 들어 첫번째 행의 식에 2를 곱해 두 식을 연산하여 $y$ 만 나타나도록 해보자. 

$$
\begin{matrix}
    2x + 4y = 6 \\
    2x + 3y = 4
\end{matrix}
$$

$$
-y = -2 \implies y = 2
$$

이 값을 다시 저 두 식 중 아무거나에 대입하면 다음을 얻는다. 

$$
2x = -2 \implies x = -1
$$

여기서 수행한 연산들을 곰곰히 생각해보자.  

먼저 첫번째 식의 양변에 2를 곱하여, 두번째 식과 $2x$ 부분으로 통일시켰다.  

그 다음, 두번째 식을 첫번째 식으로 빼서, 미지수 $x$ 를 아에 지구상에서 존재 자체를 없애버렸다.  

이 두연산이 이제 알아볼 가우스 소거법의 핵심이다. 물론 딱 하나 연산이 하나 더 있긴 한데, 그건 그냥 단순히 두 식의 순서를 바꾸는 거다. 아래 처럼 말이다. 

$$
\begin{matrix}
    2x + 3y = 4\\
    x + 2y = 3
\end{matrix}
$$

이 3가지 연산이 가우스 소거법의 핵심이다.  
그리고 놀랍게도 이미 가우스 소거법을 어떻게 하는지 이미 살펴봤다.  
위 예제를 행렬의 형태로 다시 생각해보자. 

$$
\begin{matrix}
    x + 2y = 3 \\
    2x + 3y = 4
\end{matrix} \implies \begin{bmatrix}
    1 & 2 \\ 2 & 3
\end{bmatrix}\begin{bmatrix}
    x \\ y
\end{bmatrix} = \begin{bmatrix}
    3 \\ 4
\end{bmatrix}
$$

여기서 앞선 연립방정식 예제와 비슷하게 진행해보자. 다시 정리하면 앞서 예시에서는 첫번째 식에 2를 곱하여 두번째 식에 빼줬다. 비슷하게, 저 $2 \times 2$ 행렬의 첫번째 행에 2를 곱한 것을 두번째 행에 빼주면 아래와 같이 나타낼 수 있다. 물론, 오른쪽 $\begin{bmatrix} 3 \\ 4\end{bmatrix}$ 에도 동일하게 수행해주어야 한다. 

$$
\begin{bmatrix}
    1 & 2 \\ 0 & -1
\end{bmatrix}\begin{bmatrix}
    x \\ y
\end{bmatrix} = \begin{bmatrix}
    3 \\ -2
\end{bmatrix}
$$

짜잔, 이를 보기 쉽게 다시 식으로 나타내면 아래와 같다.  

$$
\begin{matrix}
    x + 2y = 3 \\
    -y = -2
\end{matrix}
$$

이를 통해 간단히 $y = 2$, $x = -1$ 를 구할 수 있다. 이게 가우스 소거법이다.  

다른 예시도 봐보자. 예시 생각하기 귀찮으니 그냥 책에 나온거 가져오겠다. 

아래와 같이 3개의 식에 대해 풀어보자. 

$$
\begin{matrix}
    2u & + v & + w & =  &5 \\
    4u & - 6v & & = & -2 \\
    -2u & +7v & +2w & = & 9
\end{matrix}
$$

보면 일단 아래 두 식들에 대해 미지수 $u$ 를 지울 수 있을 것 같다. 아래 두 식에 대해 첫번째 식에 대해 각각 $2, 1$ 을 곱한 결과를 빼줌으로써 지울 수 있을 것 같다. 

$$
\begin{matrix}
    2u & + v & + w & =  &5 \\
     & - 8v & -2w & = & -12 \\
     & 8v & +3w & = & 14
\end{matrix}
$$

그리고 이번엔 두번째 식과 세번째 식의 관계에서, 세번째 식에서 $v$ 를 지울 수 있을 것 같다. 두번째 식의 $-1$ 을 곱한 결과를 세번째 식에 뺴줌으로써 $v$ 를 ntr 해버리자. 

$$
\begin{matrix}
    2u & + v & + w & =  &5 \\
     & - 8v & -2w & = & -12 \\
     &  & w & = & 2
\end{matrix}
$$

짜잔, 이제 이를 통해 $w=2$ 를 간단히 도출 할 수 있고, 이를 두번째 식에 대입하여 $v =1$ 을 도출할 수 있으며, 이 두 값을 첫번째 식에 대입하여 $u = 1$ 을 간단히 구할 수 있다.  

저 가우스 소거법 결과를 보면, 왼쪽 부분이 삼각형의 형태를 띄고 있다. 이를 행렬로 나타내면 다음과 같은데, 

$$
\begin{bmatrix}
    2 & 1 & 1 \\
    & -8 & -2 \\
    & & 1
\end{bmatrix}\begin{bmatrix}
    u \\ v \\ w
\end{bmatrix} = \begin{bmatrix}
    5 \\ -12 \\ 2
\end{bmatrix}
$$

$Ax = b$ 의 형태에서, 저 행렬 $A$ 와 같은 형태를 삼각행렬이라고 하며, 정확히는 대각성분 기준 아래 부분이 모두 $0$ 의 값을 가지므로 **상삼각행렬 (Upper triangular matrix)** 이라고 하고, 보통 앞글자를 따서 $U$ 라고 표기한다. 반대로 대각성분 기준 위쪽이 모두 $0$ 인 경우는 **하삼각행렬 (Lower triangular matrix)** 이라고 하며, 마찬가지로 $L$ 로 표기한다.  

아무튼 이제 준비물은 다 알았으니, 선형방정식을 어떻게 해결하는가를 살펴보자. 

## Triangular factorization $A = LU$

그래서 앞서 봤던 것처럼, 기존 연립방정식을 그냥 풀면 머리 아프니까 풀기 쉽도록 변형을 하였다. 즉, 기존 행렬 $A$ 를 더 풀기 쉽게 어떤 연산을 통해서 $U$ 로 나타낸 것이다. 

$$
Ax = b \implies Ux = b'
$$

그런데 여기서, 우리가 했던 뭐 첫번째 식에서 2를 곱한 결과를 두번째 식에 빼주고 이런 연산을 행렬로 나타낼 수 있다. 이러한 연산을 나타내는 행렬을 **기본행렬 (Elementary matrix)** 이라고 한다. 한번 알아보자. 

### 기본행렬이 뭔데, 

기본행렬 (Elementary matrix) 란 무엇이냐, 항등행렬 $I$ 에 대해서 기본적인 행 연산을 수행하여 얻은 행렬, 즉 결과를 말한다.  

아.. 행 연산..? 놀랄 것 없다. 앞서 우리가 본 3가지 연산을 말하는 것이다. 행끼리 교환, 행에 상수배, 행끼리 덧셈 요거 말이다. 그래서 앞선 예시를 다시 가져오자.  

$$
Ax = \begin{bmatrix}
    2 & 1 & 1 \\
    4 & -6 & 0 \\
    -2 & 7 & 2
\end{bmatrix}\begin{bmatrix}
    u \\ v \\ w
\end{bmatrix} = \begin{bmatrix}
    5 \\ -2 \\ 9
\end{bmatrix} = b
$$

여기서 우리가 처음 수행했던 건, 먼저 첫번째 행에 2를 곱한 후, 그 결과를 두번째 행에 빼준 것이다. 

$$
\begin{bmatrix}
    2 & 1 & 1 \\
    0 & -8 & -2 \\
    -2 & 7 & 2
\end{bmatrix}\begin{bmatrix}
    u \\ v \\ w
\end{bmatrix} = \begin{bmatrix}
    5 \\ -12 \\ 9
\end{bmatrix}
$$

이 연산을 항등 행렬 $I$ 에 똑같이 수행해보자. 

$$
\begin{bmatrix}
    1 & & \\
    & 1 & \\
    & & 1
\end{bmatrix} \to \begin{bmatrix}
    1 & & \\
    -2 & 1 & \\
    & & 1
\end{bmatrix}
$$

자, 이 결과가 바로 우리가 말한 기본 행렬이다. 아 쉽다. 그래서 저 기본 행렬을 초기 $A$ 에 다가 행렬곱을 수행하면, 우리가 수행했던 연산 결과 대로 나온다.  

$$
\begin{bmatrix}
    1 & & \\
    -2 & 1 & \\
    & & 1
\end{bmatrix}\begin{bmatrix}
    2 & 1 & 1 \\
    4 & -6 & 0 \\
    -2 & 7 & 2
\end{bmatrix} = \begin{bmatrix}
    2 & 1 & 1 \\
    0 & -8 & -2 \\
    -2 & 7 & 2
\end{bmatrix}
$$

아 슬슬 감이 올 것이다. 그럼 이어서 가보자. 다음 연산은 첫번째 행에 $-1$ 을 곱하고 세번째 행에 뺴주는 것이다. 이걸 기본 행렬로 나타내면 다음과 같다. 

$$
\begin{bmatrix}
    1 & & \\
    & 1 & \\
    1 & & 1 
\end{bmatrix}\begin{bmatrix}
    2 & 1 & 1 \\
    0 & -8 & -2 \\
    -2 & 7 & 2
\end{bmatrix} = \begin{bmatrix}
    2 & 1 & 1 \\
    0 & -8 & -2 \\
    0 & 8 & 3
\end{bmatrix}
$$

요런식으로 반복하다 보면, 다음을 도출할 수 있다!!!

$$
\begin{bmatrix}
    1 & & \\
    & 1 & \\
    & 1 & 1
\end{bmatrix}\begin{bmatrix}
    1 & & \\
    & 1 & \\
    1 & & 1 
\end{bmatrix}\begin{bmatrix}
    1 & & \\
    -2 & 1 & \\
    & & 1
\end{bmatrix}\begin{bmatrix}
    2 & 1 & 1 \\
    4 & -6 & 0 \\
    -2 & 7 & 2
\end{bmatrix} = \begin{bmatrix}
    2 & 1 & 1 \\
    & -8 & -2 \\
    & & 1
\end{bmatrix} = U
$$

이제 감이 짝짝 오는가, 저 기본행렬들을 각각 순서대로 $E_1, E_2, E_3$ 이라고 해보자. 그러면 다음과 같다. 

$$
E_3 E_2 E_1 A = U
$$

자자자자..... 이 파트 제목을 보자.. $A=LU$ .. 슬슬 감이 오지 않는가. 저 $E_3 E_2 E_1$ 을 계산해보자. 

$$
\begin{bmatrix}
    1 & & \\
    & 1 & \\
    & 1 & 1
\end{bmatrix}\begin{bmatrix}
    1 & & \\
    & 1 & \\
    1 & & 1 
\end{bmatrix}\begin{bmatrix}
    1 & & \\
    -2 & 1 & \\
    & & 1
\end{bmatrix} = \begin{bmatrix}
    1 & & \\
    -2 & 1 & \\
    -1 & 1 & 1
\end{bmatrix}
$$

결과를 보면, 대각 성분 위로 모두 $0$ 인 하삼각행렬의 형태이다. 이 행렬을 $L^{-1}|$ 이라고 표기하면, 

$$
L^{-1}A = U \implies LL^{-1}A = LU \implies A = LU
$$

즉, 이러한 결과를 **삼각 분해 (Triangular factorization)** 라고 한다. 

근데 여기서 우리가 하나 빼먹은 연산이 하나 있지 않은가, 바로 서로 다른 두 행의 위치를 바꾸는 연산 말이다. 사실 이도 아주 간단하게 기본행렬로 나타낼 수 있다. 만약 첫번째 행과 두번째 행을 위치를 바꾸겠다고 하자. 그러면, 

$$
\begin{bmatrix}
    1 & & \\
    & 1 & \\
    & & 1
\end{bmatrix} \to \begin{bmatrix}
    & 1 & \\
    1 & & \\
    & & 1
\end{bmatrix}
$$

짠, 이게 해당 연산의 기본행렬이다. 이를 임의의 행렬 $A$ 에 곱해주면 행렬 $A$ 의 두 행의 위치가 서로 바뀔 것이다.  

> 여기서 질문, 기본 행렬 $E$ 에 대해서 왜 $AE$ 가 아닌 $EA$ 로 곱해주어야 하는가? $AE$ 는 안됨? 그 이유는 무엇이냐, 우리가 수행하는 가우스 소거법의 각 연산들은 **행연산** 이기 때문이다. 행렬에 대해 행을 기준으로 연산을 수행한다는 것이다. 주어진 임의의 행렬 $A$ 에 대해서, 어떤 임의의 행렬 $B$ 를 오른쪽에서 곱하면, 이는 행렬 $A$ 의 열(Column) 에 대한 선형결합이다. 반대로 $A$ 의 왼쪽에서 곱하면 이는 행렬 $A$ 의 행(Row) 에 대한 선형결합이라고 볼 수 있다. 즉, 간단히 말하면, 왼쪽에서 곱하는건 행렬 $A$ 의 행들에, 오른쪽에서 곱하는건 행렬 $A$의 열들에 영향을 준다는 것이다. 많이 간단하게 말하긴 했지만, 아무튼 우리가 여기서 수행하는 가우스 소거법의 각 연산들은 행연산이므로, 왼쪽에서 곱해주어야 한다. 

그래서 이렇게 행들에 순서를 바꾸는 기본행렬을 **순열행렬 (Permutation matrix)** 라고 하고, $P$ 로 표기한다. 따라서 이를 반영하면, $A = LU$ 의 일반적인 형태는 다음과 같다. 

$$
PA = LU
$$

### Pivot, $A = LDU$

Pivot 에 대해 알아보자. Pivot을 한국어로 뭐라할 지 몰라서 그냥 Pivot 이고 작성하겠다. Pivot 이란 무엇이냐, 우리가 앞서서 가우스 소거법을 통해 행렬 $A$ 를 $U$ 로 변환하였다. 여기서 Pivot 이란게 무엇이냐, 정의로는 가우스 소거법에서 다른 행의 성분을 $0$ 으로 지우기 위해 기준으로 삼는 $0$ 이 아닌 첫번째 성분을 말한다. 아래 예시로 보자. 

$$
U = \begin{bmatrix}
    2 & 1 & 1 \\
    & -8 & -2 \\
    & & 1
\end{bmatrix} 
$$

우리의 알선 예시로 도출한 상삼각행렬 $U$ 이다. 여기서 각 행에서 $0$ 이 아닌 첫번째 성분들, $2, -8, 1$ 이 Pivot 이 되는 것이다.  

그래서 하려는 말이 무엇이냐, 앞선 예시 결과를 다시 가져오자. 

$$
L^{-1}A = \begin{bmatrix}
    1 & & \\
    -2 & 1 & \\
    -1 & 1 & 1
\end{bmatrix}\begin{bmatrix}
    2 & 1 & 1 \\
    4 & -6 & 0 \\
    -2 & 7 & 2
\end{bmatrix} = \begin{bmatrix}
    2 & 1 & 1 \\
    & -8 & -2 \\
    & & 1
\end{bmatrix} = U
$$

즉, 

$$
A = \begin{bmatrix}
    2 & 1 & 1 \\
    4 & -6 & 0 \\
    -2 & 7 & 2
\end{bmatrix} = \begin{bmatrix}
    1 & & \\
    2 & 1 & \\
    1 & 1 & 1
\end{bmatrix}\begin{bmatrix}
    2 & 1 & 1 \\
    & -8 & -2 \\
    & & 1
\end{bmatrix} = LU
$$

자 이를 다시 보자. 보면, $L$ 은 대각 성분이 모두 $1$ 이지만, $U$ 의 대각 성분들은 우리가 구한 Pivot들, $2, -8, 1$ 이다. 그래서 요것도 대각 성분이 $1$ 이 되게끔 하여, $L$ 과 대칭을 이루게 하고 싶다. 그래서 이러한 Pivot을 대각 성분으로 가지는 대각행렬 $D$ 를 도입하여, $U$ 를 다시 분해하여 $DU'$ 의 형태로 나타내고자 하는 것이다.  

$$
U = \begin{bmatrix}
    2 & & \\
    & -8 & \\
    & & 1
\end{bmatrix}\begin{bmatrix}
    1 & \frac{1}{2} & \frac{1}{2} \\
    & 1 & \frac{1}{4} \\ 
    & & 1
\end{bmatrix} = DU'
$$

요렇게 하면 $L, U$ 모두 대각성분이 $1$ 로 이루어져 대칭을 이루게 된다. 최종적으로 다음과 같다는 것이다.  

$$
PA = LDU
$$

> 여기서 중요한 점이 있는데, $A = LDU$ 가 되게끔 하는 행렬 $l,D,U$ 는 유일하다는 것이다. 다시 말해, 복수해가 없다. 하지만 $A = LU$ 에 대해선, $L,U$ 는 유일하지 않다. 즉, 복수해가 존재한다는 것이다.  

참고로 말하지만, $A = LDU$ 와 $A = LU$ 에서 행렬 $L,U$ 는 별개로 친다. 같은게 아니다... 표기만 같은 것이다. 아무튼 그래서 왜 $A=LDU$ 분해는 유일하고, $A = LU$ 는 유일하지 않은 것인가.  

앞선 예시를 다시 가져와서 설명해보자. 먼저 $A = LU$ 에 대해서다. 

$$
A = \begin{bmatrix}
    2 & 1 & 1 \\
    4 & -6 & 0 \\
    -2 & 7 & 2
\end{bmatrix} = \begin{bmatrix}
    1 & & \\
    2 & 1 & \\
    1 & 1 & 1
\end{bmatrix}\begin{bmatrix}
    2 & 1 & 1 \\
    & -8 & -2 \\
    & & 1
\end{bmatrix} = LU
$$

여기서 $LU$ 는 다음과 같음을 알 수 있다. 

$$
A = LU = (\text{$L$ 의 1열})(\text{$U$ 의 1행}) + (\text{$L$ 의 2열})(\text{$U$ 의 2행}) + (\text{$L$ 의 3열})(\text{$U$ 의 3행})
$$

즉, 여기서 간단하게 $xy = (2x)(\frac{y}{2})$ 임을 이용해서 다음 식도 같은 결과로 $A$ 가 나옴을 알 수 있다.  

$$
(2 \times \text{$L$ 의 1열})( \frac{1}{2} \times \text{$U$ 의 1행}) + (\text{$L$ 의 2열})(\text{$U$ 의 2행}) + (\text{$L$ 의 3열})(\text{$U$ 의 3행})
$$

즉, 기존 $L,U$ 에 대해, $U$ 의 특정 행에 임의의 상수 $c$ 를 곱하고, 그 값의 역을 $L$ 의 해당 열에 곱하면 새로운 $L',U'$ 를 얻을 수 있다. 즉, $A= LU$ 에서 $L,U$ 는 유일하지 않은 것이다.  

이제 $A=LDU$ 를 살펴보자. 다시 정리하면 $D$ 는 대각성분이 Pivot인 대각 행렬이고, $L$ 은 대각성분이 $1$ 인 하삼각행렬, $U$ 는 대각성분이 $1$ 인 상삼각 행렬이다. 다음과 같이 존재한다고 가정해보자. 

$$
A = L_1D_1U_1 = L_2D_2U_2
$$

여기에 대해서, 다음과 같이 연산을 수행할 수 있다. 

$$
L_2^{-1}L_1D_1U_1U_1^{-1} = L_2^{-1}L_2D_2U_2U_1^{-1}
$$

$$
L_2^{-1}L_1D_1 = D_2U_2U_1^{-1}
$$

여기서 좌변은 하삼각행렬 $L_2^{-1}, L_1$ 그리고 대각행렬 $D_1$ 이 있으므로, 요 3개의 행렬을 곱하면 하삼각행렬이 되며, 대각성분은 $D_{1}$ 와 같아진다.  

마찬가지로 우변도 보면, 우삼각행렬 $U_2, U_1^{-1}$ 그리고 대각행렬 $D_2$ 이 있으므로, 요 3개의 행렬을 곱하면 상삼각행렬이 된다. 정리하면, 아래형태라는 것이다.  

$$
\text{하삼각행렬} = \text{상삼각행렬}
$$

자 이 두개가 같으려면 어떤 경우밖에 없는가, 바로 하삼각행렬, 상삼각행렬 모두 대각성분을 제외한 나머지가 모두 $0$ 인 대각행렬이 되어야 하는 경우밖에 없다. 거기다 두 대각성분이 같아야 하므로, $D_1 = D_2$ 가 되며, $L_2^{-1}L_1 = I$, $U_2U_1^{-1} = I$. 따라서, $L_1 = L_2$, $U_1 = U2$ 가 되어야 한다. 

### Reduced row form $R$

여기서 $A=LU$ 에서 더 나아가서 행렬 $U$ 를 더 변형하여 더 간단하게 만들 수 있다. 이 결과를 Reduced row form $R$ 이라고 하는데, 어떻게 하나면, 추가적으로 모든 Pivot을 $1$ 로 만들게끔 각 행에 상수배를 곱하며, 그 이후에 해당하는 Pivot의 열에서, Pivot 기준 위의 값들이 모두 0이 되도록 상수배만큼을 빼는 작업을 수행한다. 아 말로 하니 거시기하다. 다시 예시 $U$ 를 가져와서 $R$ 로 어떻게 변경시키는지 알아보자. 

$$
U = \begin{bmatrix}
    2 & 1 & 1 \\
    & -8 & -2 \\
    & & 1
\end{bmatrix}
$$

여기 있다. 여기 Pivot이 각각 $2, -8, 1$ 인데, 모두 먼저 1로 만들어 주기 위해 각 행들에 대해 해당하는 Pivot 값으로 나눠준다.  

$$
\begin{bmatrix}
    \frac{2}{2} & \frac{1}{2} & \frac{1}{2} \\
    & \frac{-8}{-8} & \frac{-2}{-8} \\
    & & \frac{1}{1}
\end{bmatrix} = \begin{bmatrix}
    1 & \frac{1}{2} & \frac{1}{2} \\
    & 1 & \frac{1}{4}\\
    & & 1
\end{bmatrix}
$$

이제 모든 Pivot 이 $1$ 이 되었는데, 이제 각 Pivot 기준으로, 위에 위치하는 값들에 대해 모두 $0$ 으로 나타내기 위해 알맞게 해당 행의 상수배만큼을 빼주자. 먼저 세번째 행부터 시작해서, Pivot의 위로 $0$ 으로 만들도록, 세번째 행의 $\frac{1}{4}$ 만큼 곱한 결과를 두번째 행에 빼주자.

$$
\begin{bmatrix}
    1 & \frac{1}{2} & \frac{1}{2} \\ 
    & 1 & \frac{1}{4}-\frac{1}{4} \\
    & & 1
\end{bmatrix} = \begin{bmatrix}
    1 & \frac{1}{2} & \frac{1}{2} \\
    & 1 & \\
    & & 1
\end{bmatrix}
$$

아.. 예시가 쉬우니까 중간 과정은 생략하겠다. 그러면 최종적인 형태는 항등행렬 $I$ 가 될 것이다. 

$$
R = \begin{bmatrix}
    1 & & \\
    & 1 & \\
    & & 1
\end{bmatrix} = I
$$

> 후에 자세히 알아볼꺼지만, 일단 $n \times n$ 정사각행렬에서 Pivot이 $n$ 인 경우, 이러한 행렬의 $R$ 형태는 항등행렬 $I$ 와 같다. 

아 지금 예시는 조금 거시기하니까 다른 예시도 들자. 다음과 같은 $3 \times 4$ $U$ 행렬이 주어진다. 

$$
U = \begin{bmatrix}
    1 & 3 & 3 & 2 \\
    0 & 0 & 3 & 3 \\
    0 & 0 & 0 & 0 
\end{bmatrix}
$$

이 행렬은 Pivot이 두개로, 각각 $1, 3$ 이다. 마지막 행에는 Pivot이 존재하지 않는다. 이를 $R$ 로 변환해보자. 

$$
\begin{bmatrix}
    1 & 3 & 3 & 2 \\
    0 & 0 & 3 & 3 \\
    0 & 0 & 0 & 0 
\end{bmatrix} \to \begin{bmatrix}
    1 & 3 & 3 & 2 \\
    \frac{0}{3} & \frac{0}{3} & \frac{3}{3} & \frac{3}{3} \\
    0 & 0 & 0 & 0
\end{bmatrix} \to \begin{bmatrix}
    1 & 3 & 3 & 2 \\
    0 & 0 & 1 & 1 \\
    0 & 0 & 0 & 0 
\end{bmatrix}
$$

이제 모든 Pivot 을 $1$ 로 만들었으므로, 각 Pivot 의 위의 원소들을 $0$ 으로 만들기 위해 두번째 행의 $3$ 을 곱한 결과를 첫번째 행에 뺴주면 될 것 같다. 

$$
\begin{bmatrix}
    1 & 3 & 0 & -1 \\
    0 & 0 & 1 & 1 \\
    0 & 0 & 0 & 0
\end{bmatrix} = R
$$

이렇게 $R$ 이 완성된다. 

### Pivot Variables and Free Variables 

**Pivot Variables** 는 Pivot 을 포함하는 열에 해당되는 미지수를 의미하며, 반대로 **Free Variables** 는 Pivot 을 포함하는 않는 열에 해당되는 미지수를 의미한다.  

이게 뭔소리냐, 다음 선형방정식 $Rx = 0$ 을 예시로 들자. 

$$
Rx = \begin{bmatrix}
    \mathbf{1} & 3 & 0 & -1 \\
    0 & 0 & \mathbf{1} & 1 \\
    0 & 0 & 0 & 0
\end{bmatrix}\begin{bmatrix}
    u \\ v \\ w\\ y
\end{bmatrix} = \begin{bmatrix}
    0 \\ 0 \\ 0
\end{bmatrix} = 0
$$

이 경우, Pivot 은 각각 첫번째, 세번째 열에 해당되는 $1,1$ 이다. 그래서 저 Pivot 들에 해당하는 미지수를 살펴보면, 

$$
\begin{matrix}
    \mathbf{1}u + 3v -y & = & 0\\
    \mathbf{1}w + y & = & 0
\end{matrix}
$$

각각 $u, w$ 가 해당되는 것을 볼 수 있다. 이 변수들을 **Pivot variables** 이라고 한다. 반대로 Pivot variables 이 아닌 나머지 변수 $v,y$ 를 **Free variables** 이라고 한다. 저 위 식을 아래와 같이 변형할 수 있다. 

$$
\begin{matrix}
    u & = & -3v + y \\
    w & = & -y
\end{matrix}
$$

즉, Pivot variables 은 Free variable 의 값에 무엇을 주든가에 따라 결정된다. 만약 $(v,y) = (3,4)$ 를 대입하면, $(u,w) = (-5, -4)$ 가 된다. 즉 $Rx = 0$ ($Ax = 0$) 의 해 $x$ 는 다음과 같다. 

$$
x = \begin{bmatrix}
    -v + y \\
    v \\
    -y \\
    y
\end{bmatrix} = v\begin{bmatrix}
    -3 \\ 1 \\ 0 \\ 0
\end{bmatrix} + y\begin{bmatrix}
    1 \\ 0 \\ -1 \\ 1
\end{bmatrix}
$$

다시말해서, $Rx=0$ 의 해, 즉, $Ax=0$ 에 대해 $A$ 의 영공간 $N(A)$ 는 $(-3, 1, 0, 0)$, $(1, 0, -1, 1)$ 의 선형결합으로 나타난다. 이때 $(v, y)$ 에 대해 $(1,0), (0,1)$ 인 경우, 즉 $x = (-3, 1, 0, 0), x = (1, 0, -1, 1)$ 를 **Special solution** 이라고 하며, 모든 해는 이러한 Special solution 의 선형결합으로 나타낼 수 있다.  

> 임의의 행렬 $m \times n$ $A$ 에 대해서, $n > m$ 인 경우, $Ax=0$ 에는 최소 하나 이상의 Speicial solution 이 존재한다. 

## 자 그래서 $Ax = b$ 

그래서 이제 싹다 다시 정리해보자. $Ax = b$ 는 어떻게 푸냐? 

1. 먼저 $Ax = b$ 에 대해서, $Ax=b$ 그대로 풀든 $Ux = L^{-1}b$ 로 풀든, 뭘 더하든간에, 해당 식을 만족하는 $x_p$ 값 하나를 찾는다. 이는 Free variable 에 $0$ 을 넣어 찾을 수 있다. 
2. 이제 이에 대해서, $Ax_n = 0$, $Ux_n = 0$ 이 되게끔 하는 Special solution $x_n$ 들을 찾는다. 이는 Free variable 에 하나씩 $1$ 을 대입하여 찾을 수 있다. 
3. 그 후, 최종적인 Complete solution $x$ 는 $x_p + \text{Special solutions 의 선형결합}$ 으로 찾을 수 있다.  

국밥 예시를 가져와보자. 

$$
Ux = \begin{bmatrix}
    1 & 3 & 3 & 2 \\
    0 & 0 & 3 & 3 \\
    0 & 0 & 0 & 0
\end{bmatrix}\begin{bmatrix}
    u \\ v \\ w \\ y
\end{bmatrix} = \begin{bmatrix}
    1 \\ 3 \\ 0
\end{bmatrix}
$$

> 여기서 잠깐, $Ax=b$ 에 대해서, 해당 선형방정식의 해 $x$ 가 존재하기 위해선 $b$ 가 행렬 $A$ 의 열공간 $C(A)$ 에 포함되어야 한다고 했었다. 그러기 위해서는 $b=(b_1, b_2, b_3)$ 에서 $b_1, b_2, b_3$ 가 이러한 열공간에 포함되기 위해 각 값에 조건이 두어져야 하는데, 예시로 보자. $$Ax = \begin{bmatrix}1 & 3 & 3 & 2 \\ 2 & 6 & 9 & 7 \\ -1 & -3 & 3 & 4\end{bmatrix}\begin{bmatrix}u \\ v \\ w \\ y\end{bmatrix} = \begin{bmatrix}b_1 \\ b_2 \\ b_3\end{bmatrix} = b$$ 여기에 대해서, 해당 선형방정식을 $Ux = L^{-1}b$ 로 축소시키면 다음과 같다. $$\begin{bmatrix}1 & 3 & 3 & 2 \\ 0 & 0 & 3 & 3 \\ 0 & 0 & 0 & 0\end{bmatrix}\begin{bmatrix}u \\ v \\ w \\ y\end{bmatrix} = \begin{bmatrix} b_1 \\ b_2 - 2b_1 \\ b_3 - 2b_2 + 5b_1 \end{bmatrix}$$ 여기서 보면 알 수 있듯이, 이 식이 성립하기 위해서는 $b_3 - 2b_2 + 5b_1 = 0$ 이 성립해야 한다. 즉, $b = (b_1, b_2, b_3)$ 가 $C(A)$ 에 포함되기 위해선 저 조건이 성립해야 한다. $b = (1,1,1)$ 이런건 안되고, $b = (1,5,5)$ 나 $b = (2, 5, 0)$ 이런거만 된다는 것이다.  

아무튼 다시 돌아와서, 저 위 식을 통해, $x$ 는 다음과 같이 나타낼 수 있다.  

$$
\begin{matrix}
    3w + 3y & = & 3 \\
    u + 3v + 3w + 2y & = & 1
\end{matrix} ~\to~ \begin{matrix}
    w & = & 1-y \\
    u & = & -2 -3v + y
\end{matrix}
$$

$$
x = \begin{bmatrix}
    -2 \\ 0 \\ 1 \\ 0
\end{bmatrix} + v\begin{bmatrix}
    -3 \\ 1 \\ 0 \\ 0
\end{bmatrix} + y\begin{bmatrix}
    1 \\ 0 \\ -1 \\ 1
\end{bmatrix}
$$

$$
x_p = \begin{bmatrix}
    -2 \\ 0 \\ 1 \\ 0
\end{bmatrix}, \quad x_n = v\begin{bmatrix}
    -3 \\ 1 \\ 0 \\ 0
\end{bmatrix} + y\begin{bmatrix}
    1 \\ 0 \\ -1 \\ 1
\end{bmatrix}, \quad x = x_p + x_n
$$

아 귀찮으니 설명 생략하겠다. 
