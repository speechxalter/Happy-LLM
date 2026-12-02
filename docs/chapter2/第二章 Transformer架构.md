# 第二章 Transformer 架构

## 2.1 注意力机制

### 2.1.1 什么是注意力机制

随着 NLP 从统计机器学习向深度学习迈进，作为 NLP 核心问题的文本表示方法也逐渐从统计学习向深度学习迈进。正如我们在第一章所介绍的，文本表示从最初的通过统计学习模型进行计算的向量空间模型、语言模型，通过 Word2Vec 的单层神经网络进入到通过神经网络学习文本表示的时代。但是，从 计算机视觉（Computer Vision，CV）为起源发展起来的神经网络，其核心架构有三种：

- **前馈神经网络（**Feedforward Neural Network，FNN），即数据从输入层**单向流动**到输出层，**无循环结构**，各层之间通过全连接或特定方式传递信息，其中多层感知机（Multi-Layer Perceptron，MLP）是最常见的形式，每一层的神经元都和上下两层的每一个神经元完全连接，如图2.1所示:

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/2-figures/1-0.png" alt="图片描述" width="90%"/>
  <p>图2.1 全连接神经网络</p>
</div>

- **卷积神经网络**（Convolutional Neural Network，CNN），即**训练参数量远小于全连接神经网络的卷积层**来进行**特征提取和学习**，如图2.2所示:

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/2-figures/1-1.png" alt="图片描述" width="90%"/>
  <p>图2.2 卷积神经网络</p>
</div>
> [!NOTE]
>
> **GPT那边有解释CNN网络，记得看一下**


- 循环神经网络（Recurrent Neural Network，RNN），**能够使用历史信息作为输入、包含环和自重复的网络**，如图2.3所示:

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/2-figures/1-2.png" alt="图片描述" width="90%"/>
  <p>图2.3 循环神经网络</p>
</div>

由于 NLP 任务所需要处理的文本往往是序列，因此**专用于处理序列、时序数据的 RNN** 往往能够在 NLP 任务上**取得最优的效果**。事实上，在注意力机制横空出世之前，RNN 以及 RNN 的衍生架构 LSTM 是 NLP 领域当之无愧的霸主。例如，我们在第一章讲到过的开创了预训练思想的文本表示模型 **ELMo**，就是使用的**双向 LSTM 作为网络架构**。

但 RNN 及 LSTM 虽然具有**捕捉时序信息、适合序列生成**的优点，却有**两个难以弥补的缺陷**：

1. 序列依序计算的模式能够很好地模拟时序信息，但**限制了计算机并行计算的能力**。由于序列需要**依次输入、依序计算**，图形处理器（Graphics Processing Unit，GPU）并行计算的能力受到了极大限制，导致 RNN 为基础架构的模型虽然参数量不算特别大，但计算时间成本却很高；

2. **RNN 难以捕捉长序列的相关关系**。在 RNN 架构中，**距离越远的输入之间的关系就越难被捕捉**，同时 RNN 需要将**整个序列读入**内存依次计算，也限制了序列的长度。虽然 LSTM 中通过门机制对此进行了一定优化，但对于较远距离相关关系的捕捉，RNN 依旧是不如人意的。

针对这样的问题，Vaswani 等学者参考了在 CV 领域被提出、被经常融入到 RNN 中使用的注意力机制（Attention）（注意，虽然注意力机制在 NLP 被发扬光大，但其确实是在 CV 领域被提出的），创新性地搭建了**完全由注意力机制构成的神经网络——Transformer**，也就是大语言模型（Large Language Model，LLM）的鼻祖及核心架构，从而让注意力机制一跃成为深度学习最核心的架构之一。

那么，究竟什么是注意力机制？

注意力机制最先源于计算机视觉领域，其核心思想为**当我们关注一张图片，我们往往无需看清楚全部内容而仅将注意力集中在重点部分即可**。而在自然语言处理领域，我们往往也可以通过**将重点注意力集中在一个或几个 token，从而取得更高效高质的计算效果**。

注意力机制有三个核心变量：**Query**（查询值）、**Key**（键值）和 **Value**（真值）。我们可以通过一个案例来理解每一个变量所代表的含义。例如，当我们有一篇新闻报道，我们想要找到这个报道的时间，那么，我们的 Query 可以是类似于“时间”、“日期”一类的向量（为了便于理解，此处使用文本来表示，但其实际是稠密的向量），Key 和 Value 会是整个文本。通过对 Query 和 Key 进行运算我们可以得到一个权重，这个权重其实反映了从 Query 出发，对文本每一个 token 应该分布的注意力相对大小。通过把权重和 Value 进行运算，得到的最后结果就是从 Query 出发计算整个文本注意力得到的结果。

具体而言，注意力机制的特点是通过计算 **Query** 与**Key**的相关性为真值加权求和，从而拟合序列中每个词同其他词的相关关系。

### 2.1.2 深入理解注意力机制

刚刚我们说到，注意力机制有三个核心变量：**查询值 Query**，**键值 Key** 和 **真值 Value**。接下来我们以字典为例，逐步分析注意力机制的计算公式是如何得到的，从而帮助读者深入理解注意力机制。首先，我们有这样一个字典：

```json
{
    "apple":10,
    "banana":5,
    "chair":2
}
```

此时，字典的键就是注意力机制中的键值 Key，而字典的值就是真值 Value。字典支持我们进行精确的字符串匹配，例如，如果我们想要查找的值也就是查询值 Query 为“apple”，那么我们可以直接通过将 Query 与 Key 做匹配来得到对应的 Value。

但是，如果我们想要匹配的 Query 是一个包含多个 Key 的概念呢？例如，我们想要查找“fruit”，此时，我们应该**将 apple 和 banana 都匹配到，但不能匹配到 chair**。因此，我们往往会选择将 Key 对应的 Value 进行组合得到最终的 Value。

例如，当我们的 Query 为“fruit”，我们可以**分别给三个 Key 赋予如下的权重**：

```json
{
    "apple":0.6,
    "banana":0.4,
    "chair":0
}
```

那么，我们最终查询到的值应该是：

$$
value = 0.6 * 10 + 0.4 * 5 + 0 * 2 = 8
$$

**给不同 Key 所赋予的不同权重，就是我们所说的注意力分数**，也就是为了查询到 Query，我们应该赋予给每一个 Key 多少注意力。但是，如何针对每一个 Query，计算出对应的注意力分数呢？从直观上讲，我们可以认为 Key 与 Query 相关性越高，则其所应该赋予的注意力权重就越大。但是，我们如何能够找到一个合理的、能够计算出正确的注意力分数的方法呢？

在第一章中，我们有提到词向量的概念。**通过合理的训练拟合，词向量能够表征语义信息，从而让语义相近的词在向量空间中距离更近，语义较远的词在向量空间中距离更远**。我们往往用欧式距离来衡量词向量的相似性，但我们同样也可以用**点积**来进行度量：

$$
v·w = \sum_{i}v_iw_i
$$

根据词向量的定义，**语义相似的两个词对应的词向量的点积应该大于0，而语义不相似的词向量点积应该小于0**。

**假设 $q,k,v$ 维度分别为：**

<img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261120211941298.png" alt="image-20261120211941298" style="zoom:50%;" />

那么，我们就可以用点积来计算词之间的相似度。假设我们的 Query 为“fruit”，对应的词向量为 $q$ ；我们的 Key 对应的词向量为 $k = [k_{apple};k_{banana};k_{chair}]$ ,则我们可以计算 Query 和每一个键的相似程度：

$$
x = qK^T
$$

此处的 K 即为将所有 Key 对应的词向量堆叠形成的矩阵。基于矩阵乘法的定义，x 即为 q 与每一个 k 值的点积。现在我们得到的 x 即反映了 Query 和每一个 Key 的相似程度，**我们再通过一个 Softmax 层将其转化为和为 1 的权重**：

$$
\text{softmax}(x)_i = \frac{e^{xi}}{\sum_{j}e^{x_j}}
$$

这样，得到的向量就能够反映 Query 和每一个 Key 的相似程度，同时又相加权重为 1，也就是我们的**注意力分数**了。最后，我们再将得到的**注意力分数和值向量做对应乘积**即可。根据上述过程，我们就可以得到注意力机制计算的基本公式：

（形状：$1×d_k×d_k×n×n×d_v=1×d_v$）
$$
attention(Q,K,V) = softmax(qK^T)v
$$

不过，此时的值还是一个标量，同时，我们此次只查询了一个 Query。我们可以将值转化为维度为 $d_v$ 的向量，**同时一次性查询多个 Query，同样将多个 Query 对应的词向量堆叠在一起形成矩阵 Q**，得到公式：

$$
attention(Q,K,V) = softmax(QK^T)V
$$

目前，我们离标准的注意力机制公式还差最后一步。在上一个公式中，**如果 Q 和 K 对应的维度 $d_k$ 比较大，softmax 放缩时就非常容易受影响，使不同值之间的差异较大，从而影响梯度的稳定性**。因此，我们要将 Q 和 K 乘积的结果做一个放缩：

$$
attention(Q,K,V) = softmax(\frac{QK^T}{\sqrt{d_k}})V
$$

这也就是注意力机制的核心计算公式了。

> [!NOTE]
>
> **补充：关于为什么是$attention(Q,K,V)=softmax(\frac{QK^T}{\sqrt{d_k}})V$**
>
> **概括：因为除以$\sqrt{d_k}$，能够使缩放后的点积具有与维度无关的方差。**
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261120213256842.png" alt="image-20261120213256842" style="zoom:50%;" />
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261120213334974.png" alt="image-20261120213334974" style="zoom:50%;" />
>
> 输入幅度较大时，Softmax 的输出越来越接近一个 One-Hot 向量。
>
> 这就是所谓的 Softmax 饱和现象
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261120213505249.png" alt="image-20261120213505249" style="zoom:50%;" />

### 2.1.3 注意力机制的实现

基于上文，我们可以很简单地使用 **Pytorch** 来实现注意力机制的代码：

```python
'''注意力计算函数'''
def attention(query, key, value, dropout=None):   #dropout=none表示调用函数时，可以不提供dropout参数
    '''
    args:
    query: 查询值矩阵
    key: 键值矩阵
    value: 真值矩阵
    '''
    # 获取键向量的维度，键向量的维度和值向量的维度相同，即每个key的维度与value的维度相同
    d_k = query.size(-1)     #获取Q矩阵最后一个维度的大小，并赋值给d_k
    # 计算Q与K的内积并除以根号dk
    # transpose——相当于转置
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    # Softmax
    p_attn = scores.softmax(dim=-1)
    if dropout is not None:
        p_attn = dropout(p_attn)
        # 采样
     # 根据计算结果对value进行加权求和
    return torch.matmul(p_attn, value), p_attn

```

注意，在上文代码中，我们假设输入的 q、k、v 是已经经过转化的词向量矩阵，也就是公式中的 Q、K、V。我们仅需要通过上述几行代码，就可以实现核心的注意力机制计算。

> [!NOTE]
>
> 代码逐段解读：
>
> #### Tensor.size( )
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261120214938046.png" alt="image-20261120214938046" style="zoom:50%;" />
>
> 我们执行：
>
> ```
> x.size()
> ```
>
> 得到：
>
> ```
> torch.Size([2, 3])
> ```
>
> 也就是说，`size()` 用于获取 Tensor 的形状（Shape）。
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261120215038168.png" alt="image-20261120215038168" style="zoom:50%;" />
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261120215100834.png" alt="image-20261120215100834" style="zoom:50%;" />
>
> #### key.transpose（-2, -1）
>
> `transpose()` 是 PyTorch 中用于交换两个维度的函数。
>
> 例如：
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261120215244770.png" alt="image-20261120215244770" style="zoom:50%;" />
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261120215306098.png" alt="image-20261120215306098" style="zoom:50%;" />
>
> key.transpose是交换Key的最后两个维度
>
> #### torch.matmul()：矩阵乘法
>
> `matmul()` 不只是用于二维矩阵乘法，它也支持批量矩阵乘法（Batch Matrix Multiplication），这在 Transformer 中非常重要
>
> #### Softmax：softmax()
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261120215558831.png" alt="image-20261120215558831" style="zoom:50%;" />
>
> **第一维度为列，第二维度为行**
>
> **在行维度进行softmax计算，是因为每一行代表一个Query对于所有Key的注意力分配，经过softmax后即是注意力权重**

### 2.1.4 自注意力

根据上文的分析，我们可以发现，注意力机制的**本质**是**对两段序列的元素依次进行相似度计算，寻找出一个序列的每个元素对另一个序列的每个元素的相关度，然后基于相关度进行加权，即分配注意力**。而这两段序列即是我们计算过程中 Q、K、V 的来源。

但是，在我们的实际应用中，我们**往往只需要计算 Query 和 Key 之间的注意力结果**，很少存在额外的真值 Value。也就是说，**我们其实只需要拟合两个文本序列**。​在经典的注意力机制中，Q 往往来自于一个序列，K 与 V 来自于另一个序列，都通过参数矩阵计算得到，从而可以拟合这两个序列之间的关系。例如在 Transformer 的 **Decoder 结构中，Q 来自于 Decoder 的输入，K 与 V 来自于 Encoder 的输出**，从而拟合了编码信息与历史信息之间的关系，便于综合这两种信息实现未来的预测。

但在 Transformer 的 **Encoder 结构**中，使用的是 注意力机制的变种 —— **自注意力**（self-attention，自注意力）机制。所谓自注意力，即是**计算本身序列中每个元素对其他元素的注意力分布**，即在计算过程中，**Q、K、V 都由同一个输入通过不同的参数矩阵计算得到**。在 Encoder 中，Q、K、V 分别是输入对参数矩阵 $W_q、W_k、W_v$ 做积得到，从而拟合输入语句中每一个 token 对其他所有 token 的关系。

通过自注意力机制，我们可以找到一段文本中每一个 token 与其他所有 token 的相关关系大小，从而建模文本之间的依赖关系。​在代码中的实现，**self-attention 机制**其实是通过**给 Q、K、V 的输入传入同一个参数**实现的：

```python
# attention 为上文定义的注意力计算函数
attention(x, x, x)
```

### 2.1.5 掩码自注意力 (Mask Self-Attention)

**掩码自注意力，即 Mask Self-Attention**，是指使用注意力掩码的自注意力机制。掩码的作用是**遮蔽一些特定位置的 token**，模型在学习的过程中，会忽略掉被遮蔽的 token。

使用注意力掩码的核心动机是**让模型只能使用历史信息进行预测而不能看到未来信息**。使用注意力机制的 Transformer 模型也是通过**类似于 n-gram** 的语言模型任务来学习的，也就是对一个文本序列，**不断根据之前的 token 来预测下一个 token，直到将整个文本序列补全**。

例如，如果待学习的文本序列是 【BOS】I like you【EOS】，那么，模型会按如下顺序进行预测和学习：

    Step 1：输入 【BOS】，输出 I
    Step 2：输入 【BOS】I，输出 like
    Step 3：输入 【BOS】I like，输出 you
    Step 4：输入 【BOS】I like you，输出 【EOS】

理论上来说，只要学习的**语料**足够多，通过上述的过程，模型可以学会任意一种**文本序列的建模方式**，也就是可以对任意的文本进行补全。

但是，我们可以发现，上述过程是一个**串行的过程**，也就是需要先完成 Step 1，才能做 Step 2，接下来逐步完成整个序列的补全。我们在一开始就说过，Transformer 相对于 RNN 的核心优势之一即在于其可以**并行计算**，具有更高的计算效率。如果对于每一个训练语料，模型都需要串行完成上述过程才能完成学习，那么很明显没有做到并行计算，计算效率很低。

针对这个问题，Transformer 就提出了掩码自注意力的方法。**掩码自注意力会生成一串掩码，来遮蔽未来信息**。例如，我们待学习的文本序列仍然是 【BOS】I like you【EOS】，我们**使用的注意力掩码是【MASK】**，那么模型的**输入**为：

    <BOS> 【MASK】【MASK】【MASK】【MASK】
    <BOS>    I   【MASK】 【MASK】【MASK】
    <BOS>    I     like  【MASK】【MASK】
    <BOS>    I     like    you  【MASK】
    <BOS>    I     like    you   </EOS>

> [!NOTE]
>
> I, like, you, 【EOS】是怎么获取的呢？语料吗？**训练时可以理解有并行，但是预测如何体现并行**？

在每一行输入中，模型仍然是只看到前面的 token，预测下一个 token。但是注意，上述输入不再是串行的过程，而可以**一起并行地输入到模型中**，模型只需要**每一个样本根据未被遮蔽的 token 来预测下一个 token 即可**，从而实现了并行的语言模型。

观察上述的**掩码**，我们可以发现其**本质上是一个和文本序列等长的上三角矩阵**。我们可以简单地通过**创建一个和输入同等长度的上三角矩阵作为注意力掩码，再使用掩码来遮蔽掉输入即可**。也就是说，当输入维度为 （batch_size, seq_len, hidden_size）时，我们的 Mask 矩阵维度一般为 (1, seq_len, seq_len)（通过**广播**实现同一个 batch 中不同样本的计算）。

> [!NOTE]
>
> 关于输入维度与Mask矩阵维度
>
> 先看输入数据的维度：
>
> \[ X\in\mathbb{R}^{B\times L\times H} \]
>
> 其中：
>
> - \(B\)：batch_size，一批有多少个样本。
> - \(L\)：seq_len，**每个样本有多少个 Token**。
> - \(H\)：hidden_size，**每个 Token 的隐藏层维度**。
>
> 假设：
>
> \[ X\in\mathbb{R}^{2\times4\times768} \]
>
> 这意味着：
>
> - 一批有 2 个样本。
> - 每个样本有 4 个 Token。
> - 每个 Token 有 768 维隐藏表示。
>
> 现在，假设我们要对这两个样本分别计算 Self-Attention。
>
> 对于每个样本，注意力分数矩阵的维度都是：
>
> \[ QK^T\in\mathbb{R}^{4\times4} \]
>
> 因此，整个 Batch 的注意力分数矩阵维度是：
>
> \[ QK^T\in\mathbb{R}^{2\times4\times4} \]
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261123170938578.png" alt="image-20261123170938578" style="zoom:50%;" />

在具体实现中，我们通过以下代码生成 Mask 矩阵：

```python
# 创建一个上三角矩阵，用于遮蔽未来信息。
# 先通过 full 函数创建一个 1 * seq_len * seq_len 的矩阵
mask = torch.full((1, args.max_seq_len, args.max_seq_len), float("-inf"))
# triu 函数的功能是创建一个上三角矩阵
mask = torch.triu(mask, diagonal=1)    #diagonal=1 表示从主对角线往上偏移一条对角线开始保留。
```

生成的 Mask 矩阵会是一个上三角矩阵，**上三角位置的元素均为 -inf**，其他位置的元素置为0。

> [!NOTE]
>
> 代码解读
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261123171933811.png" alt="image-20261123171933811" style="zoom:50%;" />

在注意力计算时，我们会将计算得到的注意力分数与这个掩码做和，再进行 Softmax 操作：

```python
# 此处的 scores 为计算得到的注意力分数，mask 为上文生成的掩码矩阵
scores = scores + mask[:, :seqlen, :seqlen]
scores = F.softmax(scores.float(), dim=-1).type_as(xq)
```

通过做求和，上三角区域（也就是应该被遮蔽的 token 对应的位置）的注意力分数结果都变成了 `-inf`，而下三角区域的分数不变。再做 Softmax 操作，`-inf` 的值在经过 Softmax 之后会被置为 0，从而忽略了上三角区域计算的注意力分数，从而实现了注意力遮蔽。

> [!NOTE]
>
> 很神奇，这样softmax虽然作用在每个完整的样本上，但是因为掩码-inf存在，最后的结果近似等同于部分序列样本序列注意力分配的softmax计算结果

> [!NOTE]
>
> 代码解读：
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261123172031291.png" alt="image-20261123172031291" style="zoom:50%;" />
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261123172159310.png" alt="image-20261123172159310" style="zoom:50%;" />
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261123172230986.png" alt="image-20261123172230986" style="zoom:50%;" />
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261123172254371.png" alt="image-20261123172254371" style="zoom:50%;" />
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261123172308352.png" alt="image-20261123172308352" style="zoom:50%;" />

### 2.1.6 多头注意力

注意力机制可以实现**并行化**与**长期依赖关系拟合**，但**一次注意力计算只能拟合一种相关关系**，**单一的注意力机制很难全面拟合语句序列里的相关关系**。

> [!NOTE]
>
> #### 补充：
>
> #### Attention 的并行化优势：
>
> - 不存在 RNN 那种必须逐步传递的隐藏状态依赖。
>
> - 可以将多个 Token 的计算组织成矩阵运算。
>
> - GPU 可以充分利用矩阵运算的并行计算能力。
>
> #### 长期依赖关系指：
>
>   **一个 Token 的语义可能依赖于距离它很远的另一个 Token。**
>
>   例如：
>
>   > 我昨天在图书馆借的那本书，今天终于读完了。
>
>   这里的「读完了」与前面的「书」存在语义联系。
>
>   如果模型要理解这句话，就需要建立「书」和「读完了」之间的联系
>
> 当两个 Token 相距很远时，信息需要经过很多次隐藏状态的传递。
>
> 这会带来两个问题：
>
> - **信息衰减**：早期 Token 的信息可能在多次状态更新中逐渐丢失。
> - **梯度消失**：反向传播时，梯度需要经过多个时间步，可能逐渐变得很小。
>
> 因此，RNN 在学习长距离依赖关系时存在困难
>
> 再看 Self-Attention。
>
> 其核心计算公式为：
>
> \[ Attention(Q,K,V) = Softmax\left( \frac{QK^T}{\sqrt{d_k}} \right)V \]
>
> 我们重点看其中的注意力权重：
>
> \[ \alpha_{ij} = \frac{ \exp(q_i k_j^T/\sqrt{d_k}) }{ \sum_{t}\exp(q_i k_t^T/\sqrt{d_k}) } \]
>
> 其中：
>
> - \(q_i\)：第 \(i\) 个 Token 的 Query。
> - \(k_j\)：第 \(j\) 个 Token 的 Key。
> - \(\alpha_{ij}\)：第 \(i\) 个 Token 对第 \(j\) 个 Token 的注意力权重。
>
> 注意，这里的 \(i\) 和 \(j\) 可以相距很远。
>
> 例如，假设：
>
> - 第 2 个 Token 是「书」。
> - 第 10 个 Token 是「读完了」。
>
> 那么，第 10 个 Token 在计算注意力时，可以直接关注第 2 个 Token：
>
> \[ \alpha_{10,2} \]
>
> 如果两者之间具有较强的语义关联，模型就可以学习到较高的注意力权重
>
> #### 总结：
>
> Attention 的核心变化是打破了传统 RNN 的链式信息传递结构。
>
> - 打破链式依赖，使多个位置可以并行计算。
> - 建立直接连接，使远距离 Token 可以直接交换信息

因此 Transformer 使用了**多头注意力机制（Multi-Head Attention）**，即同时对一个语料**进行多次注意力计算**，**每次注意力计算都能拟合不同的关系，将最后的多次结果拼接起来作为最后的输出，即可更全面深入地拟合语言信息**。

在原论文中，作者也通过实验证实，多头注意力计算中，每个不同的注意力头能够拟合语句中的不同信息，如图2.4所示：

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/2-figures/1-3.jpeg" alt="图片描述" width="90%"/>
  <p>图2.4 多头注意力机制</p>
</div>

上层与下层分别是**两个注意力头**对**同一段语句序列**进行**自注意力计算**的结果，可以看到，对于不同的注意力头，能够**拟合不同层次的相关信息**。通过多个注意力头同时计算，能够更全面地拟合语句关系。

事实上，所谓的**多头注意力机制**其实就是**将原始的输入序列进行多组的自注意力处理**；然后再将每一组得到的自注意力结果拼接起来，再通过一个线性层进行处理，得到最终的输出。我们用公式可以表示为：

$$
\mathrm{MultiHead}(Q, K, V) = \mathrm{Concat}(\mathrm{head_1}, ...,
\mathrm{head_h})W^O    \\
    \text{where}~\mathrm{head_i} = \mathrm{Attention}(QW^Q_i, KW^K_i, VW^V_i)
$$

其最直观的代码实现并不复杂，即 n 个头就有 n 组3个参数矩阵，每一组进行同样的注意力计算，但由于是不同的参数矩阵从而通过反向传播实现了不同的注意力结果，然后将 n 个结果拼接起来输出即可。

> [!NOTE]
>
> 多头注意力机制：将**原始的输入序列**进行**多组的自注意力处理**，然后将每一组得到的**自注意力结果拼接**起来，再**经过一个线性层处理**，得到最终的输出。
>
> ***各个注意力头的区别**：**Attention 的计算公式是固定的，不同注意力头的区别主要来自各自独立的、可训练的** \(W_Q、W_K、W_V\) **参数矩阵**
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261123215726309.png" alt="image-20261123215726309" style="zoom:50%;" />
>
> 数学表达：
>
> \[ \boxed{ head_i= Attention(XW_Q^{(i)},XW_K^{(i)},XW_V^{(i)}) } \]
>
> 其中 \(i\) 表示第几个注意力头。
>
> 假设一个句子中有很多种关系：
>
> - 代词与指代对象的关系；
> - 动词与宾语的关系；
> - 形容词与名词的关系；
> - 其他上下文关系。
>
> 单个 Attention Head 只有一套 Q、K、V 投影参数。
>
> Multi-Head Attention 则允许模型学习多套不同的投影方式，从不同的表示子空间提取信息。

> [!NOTE]
>
> #### 多个head如何实现Concatenation?
>
> 多个head结果拼接后，**每个token的表示维度得到扩展**
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261123220449263.png" alt="image-20261123220449263" style="zoom:50%;" />
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261123220436140.png" alt="image-20261123220436140" style="zoom:50%;" />
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261123220540682.png" alt="image-20261123220540682" style="zoom:50%;" />
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261123220610939.png" alt="image-20261123220610939" style="zoom:50%;" />
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261123220718293.png" alt="image-20261123220718293" style="zoom:50%;" />

> [!NOTE]
>
> #### 基础知识补充：隐藏层维度 (≠隐藏层)
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261123220953193.png" alt="image-20261123220953193" style="zoom:50%;" />
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261123221028145.png" alt="image-20261123221028145" style="zoom:50%;" />
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261123221258218.png" alt="image-20261123221258218" style="zoom:50%;" />
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261123221322303.png" alt="image-20261123221322303" style="zoom:50%;" />
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261123221423359.png" alt="image-20261123221423359" style="zoom:50%;" />

> [!NOTE]
>
> #### 基础知识补充：FFN层 (Feed-Forward Netword)
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261123221651083.png" alt="image-20261123221651083" style="zoom:50%;" />
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261123221717951.png" alt="image-20261123221717951" style="zoom:50%;" />

但上述实现时空复杂度均较高，我们可以**通过矩阵运算巧妙地实现并行的多头计算**，其核心逻辑在于**使用三个组合矩阵来代替了n个参数矩阵的组合**，也就是**矩阵内积再拼接其实等同于拼接矩阵再内积**。具体实现可以参考下列代码：

<img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261127233023605.png" alt="image-20261127233023605" style="zoom:50%;" />

```python
import torch.nn as nn     #PyTorch 的神经网络模块，包含 Linear、Dropout、LayerNorm 等常用组件
import torch    #PyTorch 的核心库，提供张量运算、矩阵乘法等功能
import torch.nn.functional as F
import math

'''多头自注意力计算模块'''
class MultiHeadAttention(nn.Module):    #nn.Module：PyTorch 中所有神经网络模块的基类

    def __init__(self, args: ModelArgs, is_causal=False):
        # 构造函数
        # args: 模型配置对象，里面存放模型维度、注意力头数、Dropout 概率等超参数
        super().__init__()
        # 调用父类 nn.Module 的初始化函数。这是自定义 PyTorch 模块时的标准操作
        # 隐藏层维度必须是头数的整数倍，因为后面我们会将输入拆成头数个矩阵
        assert args.dim % args.n_heads == 0   #assert A：要求A必须为True，否则抛出异常停止运行
        # 每个头的维度，等于模型维度除以头的总数。
        self.head_dim = args.dim // args.n_heads
        self.n_heads = args.n_heads
#1. 定义组合矩阵（3个Linear）
        # Wq, Wk, Wv 参数矩阵，每个参数矩阵为 n_embd x dim    #n_embd是什么
        # 这里通过三个组合矩阵来代替了n个参数矩阵的组合，其逻辑在于矩阵内积再拼接其实等同于拼接矩阵再内积（一次性计算全部8个头的Q、K、V）
        # 每一个线性层其实相当于n个参数矩阵的拼接
        #nn.Linear表示一个线性变换，Y=XW+b，nn.Linear(输入特征维度,输出特征维度,是否使用偏置项)
        self.wq = nn.Linear(args.n_embd, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(args.n_embd, self.n_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(args.n_embd, self.n_heads * self.head_dim, bias=False)
#2. 定义输出投影层（一个Linear）
        # 输出权重矩阵，其输入为Concat(head_1,...,head_n_heads)，维度为 dim x dim（head_dim = dim / n_heads）
        self.wo = nn.Linear(self.n_heads * self.head_dim, args.dim, bias=False)  
        #为什么一个是self.n_head*self.head_dim，一个是args.dim？
        
#3. 定义Dropout
        # 注意力的 dropout
        self.attn_dropout = nn.Dropout(args.dropout) 
        #nn.Dropout(p)的作用是在训练过程中，按照概率p随机将部分元素置为0，并对保留下来的元素进行缩放，以实现正则化，降低过拟合风险（再仔细了解下）
        # 残差连接的 dropout
        self.resid_dropout = nn.Dropout(args.dropout)
        self.is_causal = is_causal   
        #self.is_causal 保存是否使用因果掩码的信息，供后续 forward 使用

#4. 创建注意力掩码
        # 创建一个上三角矩阵，用于遮蔽未来信息
        # 注意，因为是多头注意力，Mask 矩阵比之前我们定义的多一个维度
        if is_causal:
            mask = torch.full((1, 1, args.max_seq_len, args.max_seq_len), float("-inf"))      #torch.full(size, fill_value)，创建一个指定形状，所有元素都相同的张量
            #这里Mask形状是(1,1,T_max,T_max)的原因是现在注意力分数矩阵维度为B×H×T×T（为什么有两个T？这里B是指batch数量，H是指head数量吗）            
            mask = torch.triu(mask, diagonal=1)   #从主对角线往上偏移1条对角线开始保留，其他元素置零
            # 注册为模型的缓冲区
            self.register_buffer("mask", mask)
            #register_buffer() 用于将一个张量注册为模型的缓冲区。
            # 它有三个特点：
            # 1. 不会被当作可训练参数参与梯度更新。
            # 2. 随着模型调用 .to(device)，自动移动到对应设备，例如 GPU。
            # 3. 默认会被保存到模型的 state_dict 中。
            # 是人为规定的注意力规则，所有位置是否可见已经确定，不需要通过反向传播学习
      

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        #: torch.Tensor是类型注解
#1. 获取输入张量的维度
        # 获取批次大小和序列长度，[batch_size, seq_len, dim]
        bsz, seqlen, _ = q.shape   #这里要改，因为后面Cross-Attention中，Q和K, V各维度并不完全相同
        #例如q.shape=(2,10,512)，bsz=2, seqlen=10，即批次大小为2，序列长度为10，隐藏层维度为512

#2. 计算QKV
        # 计算查询（Q）、键（K）、值（V），输入通过参数矩阵层
        # 维度为 (B, T, n_embed) x (n_embed, dim) -> (B, T, dim)
        xq, xk, xv = self.wq(q), self.wk(k), self.wv(v)   
        #公式里X_Q=Q W_Q
        #这是什么用法? self.wq(q)?

        # 将 Q、K、V 拆分成多头，维度从(B, T, dim)变为 (B, T, n_head, dim // n_head)，然后利用转置交换第1，第2维度，变成 (B, n_head, T, dim // n_head)
        #即从(B,T,H,d_h)变成(B,H,T,d_h)
        # 因为在注意力计算中我们是取了后两个维度参与计算
        # 为什么要先按B*T*n_head*C//n_head展开再互换1、2维度而不是直接按注意力输入展开，是因为view的展开方式是直接把输入全部排开，不会改变其中的数据排列顺序
        # 然后按要求构造，可以发现只有上述操作能够实现我们将每个头对应部分取出来的目标
        xq = xq.view(bsz, seqlen, self.n_heads, self.head_dim)
        xk = xk.view(bsz, seqlen, self.n_heads, self.head_dim)
        xv = xv.view(bsz, seqlen, self.n_heads, self.head_dim)
        xq = xq.transpose(1, 2)
        xk = xk.transpose(1, 2)
        xv = xv.transpose(1, 2)
        #为什么需要交换：因为我们希望将注意力头数H放在序列长度T的前面
        #这样，后续执行矩阵乘法时，每个batch下的8个注意力头就可以作为一组批量矩阵运算来处理。也就是说，后面不需要使用 Python 的 for 循环逐个计算注意力头。
        #实现并行多头注意力的第二个关键：将注意力头作为矩阵运算的批次维度

        # 注意力计算
        # 计算 QK^T / sqrt(d_k)
        #维度为 (B, nh, T, d_h) x (B, nh, d_h, T) -> (B, nh, T, T)
        scores = torch.matmul(xq, xk.transpose(2, 3)) / math.sqrt(self.head_dim)               #head_dim是各个头的隐藏层维度，即d_h
        # 掩码自注意力必须有注意力掩码
        if self.is_causal:
            assert hasattr(self, 'mask')    #检查当前模块是否存在 mask 属性
            # 这里截取到seqlen，因为有些序列可能比 max_seq_len 短
            scores = scores + self.mask[:, :, :seqlen, :seqlen]
        # 计算 softmax，维度为 (B, nh, T, T)
        scores = F.softmax(scores.float(), dim=-1).type_as(xq)
        # 将分数转换为 32 位浮点数进行 Softmax 运算，有助于提高数值计算的稳定性
        # .type_as(xq)：将计算结果转换为与 xq 相同的数据类型
        # 做 Dropout
        scores = self.attn_dropout(scores)
        # V * Score，维度为(B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        output = torch.matmul(scores, xv)

        # 恢复时间维度并合并头。
        # 将多头的结果拼接起来, 先交换维度为 (B, T, n_head, dim // n_head)，再拼接成 (B, T, n_head * dim // n_head)
        # contiguous 函数用于重新开辟一块新内存存储，因为Pytorch设置先transpose再view会报错，
        # 因为view直接基于底层存储得到，然而transpose并不会改变底层存储，因此需要额外存储
        output = output.transpose(1, 2).contiguous().view(bsz, seqlen, -1) 
        # view用于合并最后两个维度。-1表示让python自动推断该维度大小
        # 先理解一个概念：张量的逻辑形状和它在内存中的实际存储顺序不是完全相同的概念。
        #例如，transpose() 通常不会真的把底层数据重新排列，而是通过修改张量的 stride（步长）来改变维度的访问方式。
        #所以，经过 transpose() 后，张量往往变成非连续存储的。
        #而 view() 要求张量的内存布局满足相应的连续性条件，否则可能报错。
        #contiguous() 的作用就是：
        #将张量转换为连续的内存布局，必要时重新分配并复制数据

        # 最终投影回残差流。
        output = self.wo(output)
        output = self.resid_dropout(output)
        return output
```

<img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261127233515654.png" alt="image-20261127233515654" style="zoom:50%;" />

> [!NOTE]
>
> ### 思考：模型究竟是怎样从没有标注的文本中，自己学会词语之间的语义关系的？
>
> #### 1. 模型从哪里获得训练样本
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261123214407097.png" alt="image-20261123214407097" style="zoom:50%;" />
>
> #### 2. Word2Vec：让语义相近的词的词向量相似
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261123214544689.png" alt="image-20261123214544689" style="zoom:50%;" />
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261123214628272.png" alt="image-20261123214628272" style="zoom:50%;" />
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261123214700979.png" alt="image-20261123214700979" style="zoom:50%;" />
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261123214759015.png" alt="image-20261123214759015" style="zoom:50%;" />
>
> #### 3. Transformer中语义关系的学习
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261123215025604.png" alt="image-20261123215025604" style="zoom:50%;" />

## 2.2 Encoder-Decoder

在上一节，我们详细介绍了 Transformer 的核心——注意力机制。在《Attention is All You Need》一文中，作者通过仅使用注意力机制而抛弃传统的 RNN、CNN 架构搭建出 Transformer 模型，从而带来了 NLP 领域的大变革。在 Transformer 中，使用注意力机制的是其两个核心组件——**Encoder（编码器）**和 **Decoder（解码器）**。事实上，后续基于 Transformer 架构而来的预训练语言模型基本都是对 Encoder-Decoder 部分进行改进来构建新的模型架构，例如只使用 Encoder 的 BERT、只使用 Decoder 的 GPT 等。

在本节中，我们将以上一节所介绍的注意力机制为基础，从 Transformer 所针对的 **Seq2Seq 任务**出发，解析 Transformer 的 Encoder-Decoder 结构。

### 2.2.1 Seq2Seq 模型

Seq2Seq，即序列到序列，是一种经典 NLP 任务。具体而言，是指模型**输入的是一个自然语言序列** $input = (x_1, x_2, x_3...x_n)$ ，输出的是一个**可能不等长的自然语言序列** $output = (y_1, y_2, y_3...y_m)$ 。事实上，Seq2Seq 是 NLP 最经典的任务，几乎所有的 NLP 任务都可以视为 Seq2Seq 任务。例如文本分类任务，可以视为输出长度为 1 的目标序列（如在上式中 $m$ = 1）；词性标注任务，可以视为输出与输入序列等长的目标序列（如在上式中 $m$ = $n$ ）。

机器翻译任务即是一个经典的 Seq2Seq 任务，例如，我们的输入可能是“今天天气真好”，输出是“Today is a good day.”。Transformer 是一个经典的 Seq2Seq 模型，即模型的输入为文本序列，输出为另一个文本序列。事实上，Transformer 一开始正是应用在机器翻译任务上的。

对于 Seq2Seq 任务，一般的思路是**对自然语言序列进行编码再解码**。所谓编码，就是将输入的自然语言序列**通过隐藏层编码成能够表征语义的向量（或矩阵）**，可以简单理解为更复杂的词向量表示。而解码，就是对输入的**自然语言序列编码**得到的向量或矩阵通过隐藏层输出，再**解码成对应的自然语言目标序列**。通过编码再解码，就可以实现 Seq2Seq 任务。

Transformer 中的 Encoder，就是用于上述的编码过程；Decoder 则用于上述的解码过程。Transformer 结构，如图2.5所示：

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/2-figures/2-0.jpg" alt="图片描述" width="90%"/>
  <p>图2.5 编码器-解码器结构</p>
</div>

Transformer 由 Encoder 和 Decoder 组成，**每一个 Encoder（Decoder）又由 6个 Encoder（Decoder）Layer 组成**。输入源序列会进入 Encoder 进行编码，到 Encoder Layer 的**最顶层**再将编码结果输出给 Decoder Layer 的**每一层**，通过 Decoder 解码后就可以得到输出目标序列了。

接下来，我们将首先介绍 Encoder 和 Decoder 内部传统神经网络的经典结构——**前馈神经网络（FNN）**、**层归一化（Layer Norm）**和**残差连接（Residual Connection）**，然后进一步分析 Encoder 和 Decoder 的内部结构。

### 2.2.2 前馈神经网络

前馈神经网络（**F**eed Forward **N**eural **N**etwork，下简称 FNN），也就是我们在上一节提过的**每一层的神经元都和上下两层的每一个神经元完全连接**的网络结构。每一个 Encoder Layer 都包含一个上文讲的注意力机制和一个前馈神经网络。前馈神经网络的实现是较为简单的：

```python
class MLP(nn.Module):   #nn.Module是PyTorch提供的一个基础类（Base Class）。这里是让MLP继承nn.Module，这样MLP能够使用PyTorch提供的模型管理机制
    '''前馈神经网络'''
    def __init__(self, dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        # 定义第一层线性变换，从输入维度到隐藏维度
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        #创建一个nn.Linear类的实例，并且将这个实例赋值给当前MLP对象的w1属性
        # 定义第二层线性变换，从隐藏维度到输入维度
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        # 定义dropout层，用于防止过拟合
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # 前向传播函数
        # 首先，输入x通过第一层线性变换和RELU激活函数
        # 最后，通过第二层线性变换和dropout层
        return self.dropout(self.w2(F.relu(self.w1(x))))   #这样写很有趣，一层套一层
    
```

> [!NOTE]
>
> **关于nn.Module：**
>
> `nn.Module` 是 PyTorch 提供的一个基础类（Base Class）
>
> 我们这里让 MLP 继承 `nn.Module`，意味着 MLP 可以使用 PyTorch 提供的模型管理机制。
>
> 例如：
>
> - 自动管理模型参数。
> - 自动识别模型中的子网络层。
> - 支持梯度计算。
> - 支持模型的保存和加载。
> - 支持训练模式与评估模式的切换。
>
> 这就是前面学过的面向对象编程中的继承（Inheritance）

> [!NOTE]
>
> 这里的 `: int` 和 `: float` 是 Python 的类型注解（Type Hints）。
>
> 表示我们期望 `dim`、`hidden_dim` 是整数，`dropout` 是浮点数。
>
> 它们主要用于代码可读性和静态类型检查，本身不会自动强制限制传入参数的类型。
>
> ```
> super().__init__()
> ```
>
> 因为 MLP 继承了 `nn.Module`，所以这里调用父类的初始化方法。
>
> 它会初始化 PyTorch 管理网络所需的内部机制。
>
> 你可以暂时理解为：**先让 PyTorch 把模型管理所需的基础设施准备好，然后我们再往里面添加网络层**

> [!NOTE]
>
> **关于nn.Linear( )**
>
> self.w1和self.w2都是MLP的对象所拥有的属性(Attribute)，而不是MLP对象
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261130194313319.png" alt="image-20261130194313319" style="zoom:50%;" />
>
> `nn.Linear()` 是 PyTorch 提供的线性变换层。
>
> 它的基本计算公式：
>
> \[ y=xW^T+b \]
>
> 其中：
>
> - \(x\)：输入向量。
> - \(W\)：权重矩阵。
> - \(b\)：偏置向量。
> - \(y\)：输出向量。
>
> 这里设置：
>
> ```
> bias=False
> ```
>
> 意味着不使用偏置项
>
> 假设：
>
> \[ dim=512,\qquad hidden\_dim=2048 \]
>
> 那么：
>
> \[ x\in\mathbb{R}^{512} \]
>
> 第一层线性变换的结果就是：
>
> \[ y\in\mathbb{R}^{2048} \]
>
> 注意，`self.w1` 并不是单纯的权重矩阵，而是一个 **Linear 层对象**，它内部包含可训练的权重参数：
>
> ```
> self.w1.weight
> ```



> [!NOTE]
>
> 关于Dropout：
>
> 假设：
>
> ```
> dropout = 0.1
> ```
>
> 那么在训练过程中，每个元素有 10% 的概率被随机置零。
>
> 例如，某次训练中：
>
> 原始数据：
>
> \[ x=[1,2,3,4,5] \]
>
> 经过 Dropout 后，可能变成：
>
> \[ x'=[1.11,0,3.33,4.44,0] \]
>
> 这里保留下来的元素会乘以：
>
> \[ \frac{1}{1-p}=\frac{1}{0.9} \]
>
> 这样可以保持训练时输出的期望值不变。
>
> 注意两个细节：
>
> - `model.train()`：启用 Dropout。
> - `model.eval()`：关闭 Dropout，此时 Dropout 相当于恒等映射。
>
> Dropout 的主要目的是降低神经网络对部分神经元的过度依赖，帮助缓解过拟合

> [!NOTE]
>
> 我们把前面所有计算组合起来。
>
> 假设：
>
> \[ x\in\mathbb{R}^{512} \]
>
> 第一层：
>
> \[ h_1=xW_1^T \]
>
> 其中：
>
> \[ W_1\in\mathbb{R}^{2048\times512} \]
>
> ReLU 激活：
>
> \[ h_2=\operatorname{ReLU}(h_1) \]
>
> 第二层：
>
> \[ h_3=h_2W_2^T \]
>
> 其中：
>
> \[ W_2\in\mathbb{R}^{512\times2048} \]
>
> 最后：
>
> \[ y=\operatorname{Dropout}(h_3) \]
>
> 因此，整个 MLP 可以表示为：
>
> \[ \boxed{ y=\operatorname{Dropout} \left( \operatorname{ReLU}(xW_1^T)W_2^T \right) } \]、

> [!NOTE]
>
> 在Transformer中，MLP 通常是 Feed Forward Network（FFN），属于 Transformer Block 的组成部分
>
> 假设输入 Transformer 的张量为：
>
> \[ X\in\mathbb{R}^{B\times T\times512} \]
>
> 其中：
>
> - \(B\)：Batch Size。
> - \(T\)：Sequence Length。
> - 512：Embedding Dimension。
>
> 那么这个 MLP 的维度变化为：
>
> | 操作       | 张量形状                |
> | ---------- | ----------------------- |
> | 输入 \(X\) | \(B\times T\times512\)  |
> | Linear 1   | \(B\times T\times2048\) |
> | ReLU       | \(B\times T\times2048\) |
> | Linear 2   | \(B\times T\times512\)  |
> | Dropout    | \(B\times T\times512\)  |
>
> 这里还有一个很重要的知识点：
>
> **MLP 对每个 Token 的表示分别进行相同的前馈计算。**
>
> 例如，一个句子有 10 个 Token：
>
> \[ X=[x_1,x_2,\ldots,x_{10}] \]
>
> 那么每个 Token 都会经过同样的 MLP 计算：
>
> \[ y_i=\operatorname{MLP}(x_i) \]
>
> 所有 Token 共用同一套 \(W_1,W_2\) 参数。

<img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261130164912011.png" alt="image-20261130164912011" style="zoom:67%;" />

> [!NOTE]
>
> 为什么可以直接写 `model(x)`？
>
> 因为 `MLP` 继承了 `nn.Module`，PyTorch 实现了相应的 `__call__()` 机制。调用 `model(x)` 时，PyTorch 会自动调用我们定义的 `forward(x)`，同时处理相关的钩子等机制。

注意，Transformer 的前馈神经网络是由**两个线性层中间加一个 RELU 激活函数**组成的，以及前馈神经网络还加入了一个 Dropout 层来防止过拟合。**Dropout 层只在训练时开启**，推理/测试阶段关闭，所以许多Transformer结构示意图中不会画出该层。

> [!NOTE]
>
> #### 补充学习：Dropout
>
> Dropout是一种DL中的正则化技术
>
> 思想：训练神经网络时，故意让网络的一部分神经元随机失效，迫使网络学会更加稳健的特征表示
>
> 过拟合：在训练集上的错误率低，但是在测试集（或者是实例分布）上的错误率较高，缺乏泛化能力
>
> **在训练过程中，随机将神经网络中的一部分神经元输出置为零。**
>
> 假设某一层神经网络有 10 个神经元，输出为：
>
> \[ h=[1,2,3,4,5,6,7,8,9,10] \]
>
> 现在设置：
>
> \[ p=0.3 \]
>
> 其中 \(p\) 表示 Dropout Probability，即丢弃概率。
>
> 那么，每次前向传播时，每个神经元都有 30% 的概率被随机丢弃。
>
> 某一次可能得到：
>
> \[ h'=[1,0,3,4,0,6,0,8,9,10] \]
>
> 其中第 2、5、7 个神经元被丢弃。
>
> 下一次前向传播，随机丢弃的位置可能完全不同：
>
> \[ h''=[0,2,3,0,5,6,7,0,9,10] \]
>
> 可以看到：
>
> - 第一次前向传播，部分神经元失效。
> - 第二次前向传播，另外一些神经元失效。
> - 每次训练，网络面对的有效神经元组合都可能不同。
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261130193250328.png" alt="image-20261130193250328" style="zoom:50%;" />
>
> #### 为什么随机丢弃机制的引入能够缓解过拟合？
>
> ##### 1. 减少神经元之间的过度依赖
>
> 不引入Dropout时，某些神经元可能形成**协同适应**，共同激活发挥作用并使其他神经元效果不明显
>
> 如果 \(h_1\) 或 \(h_2\) 在新数据中没有发挥作用，整个网络的预测可能就会受到很大影响
>
> 加入Dropout后，当某个神经元被随机丢弃，模型仍然需要依靠其他神经元完成预测
>
> 因此，模型会被迫学习**不能过度依赖某个神经元，不同神经元均应当具备一定的独立贡献，需要形成更加分散、稳健的特征表示**
>
> ##### 2. 相当于训练多个不同的子网络
>
> 假设一个神经网络有 100 个神经元。
>
> 每次训练时，Dropout 都会随机选择一部分神经元参与计算。
>
> 因此，每次前向传播实际上都对应一个不同的**子网络**（Subnetwork）。
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261130193810469.png" alt="image-20261130193810469" style="zoom:50%;" />
>
> 从这个角度看，Dropout类似一种**集成学习**方法。
>
> 训练过程中，不断使用不同的子网络参与学习，但**共享同一套参数**
>
> 最终，整个网络的**参数**能够**适应各种不同的神经元组合**。（重点在于不同子网络同一套参数）
>
> #### Dropout的Pytorch实现
>
> 假设输入某一层的激活值为：
>
> \[ h=[2,4,6,8,10] \]
>
> 设置：
>
> \[ p=0.2 \]
>
> 也就是每个元素有 20% 的概率被丢弃。
>
> ##### **1. 生成随机掩码（Mask）**
>
> Dropout 会生成一个随机掩码：
>
> \[ m=[1,0,1,1,1] \]
>
> 其中：
>
> - 1：保留该神经元。
> - 0：丢弃该神经元。
>
> 掩码中的每个元素可以看作一个独立的伯努利随机变量：
>
> \[ m_i\sim Bernoulli(1-p) \]
>
> 因此：
>
> \[ P(m_i=1)=1-p \]
>
> \[ P(m_i=0)=p \]
>
> ##### **2. 对输入进行逐元素相乘**
>
> 最直接的 Dropout 可以写成：
>
> \[ h'=h\odot m \]
>
> 其中 \(\odot\) 表示逐元素乘法。
>
> 于是：
>
> \[ h'=[2,0,6,8,10] \]
>
> 但是，PyTorch 实际使用了一种叫做 Inverted Dropout 的实现方式。
>
> **它还会对保留下来的神经元进行缩放。**
>
> 具体来说：
>
> \[ \boxed{ h'=\frac{h\odot m}{1-p} } \]
>
> 代入：
>
> \[ h'=\frac{[2,0,6,8,10]}{0.8} \]
>
> 得到：
>
> \[ \boxed{ h'=[2.5,0,7.5,10,12.5] } \]
>
> 这样的缩放能够**保证期望保持不变**。
>
> **训练阶段会开启缩放，测试阶段不会开**

### 2.2.3 层归一化

层归一化，也就是 **Layer Norm**，是深度学习中经典的**归一化操作**。相比于Batch Norm效果更好更常用。神经网络主流的归一化一般有两种，**批归一化（Batch Norm）**和**层归一化（Layer Norm）**。

归一化核心是**为了让不同层输入的取值范围或者分布能够比较一致**。由于深度神经网络中每一层的输入都是上一层的输出，因此多层传递下，对网络中较高的层，之前的所有神经层的参数变化会导致其输入的分布发生较大的改变。也就是说，随着神经网络参数的更新，**各层的输出分布是不相同的，且差异会随着网络深度的增大而增大**。但是，**需要预测的条件分布始终是相同的**，从而也就造成了预测的误差。

因此，在深度神经网络中，往往需要进行归一化操作，**将每一层的输入都归一化成标准正态分布**。

**批归一化(Batch Norm)**是指**在一个 mini-batch 上进行归一化，相当于对一个 batch 对样本拆分出来一部分**，首先计算样本在各个维度上的**均值**：
$$
\mu_j = \frac{1}{m}\sum^{m}_{i=1}Z_j^{i}
$$

其中， $Z_j^{i}$ 是样本 $i$ 在第 $j$ 个维度上的值，$m$ 就是 mini-batch 的大小。

再计算样本的**方差**：

$$
\sigma^2 = \frac{1}{m}\sum^{m}_{i=1}(Z_j^i - \mu_j)^2
$$

最后，对每个样本的值**减去均值再除以标准差**来将这一个 mini-batch 的样本的分布转化为**标准正态分布**：

$$
\widetilde{Z_j} = \frac{Z_j - \mu_j}{\sqrt{\sigma^2 + \epsilon}}
$$

此处加上 $\epsilon$ 这一极小量是为了**避免分母为0**。

但是，批归一化存在一些缺陷，例如：

- 当**显存有限**，**mini-batch 较小时**，Batch Norm 取的**样本的均值和方差不能反映全局的统计分布信息**，从而导致效果变差；
- 在训练时，Batch Norm **需要保存每个 step 的统计信息**（均值和方差）。在测试时，由于变长句子的特性，**测试集可能出现比训练集更长的句子**，所以**对于后面位置的 step**，是**没有训练的统计量使用的**；
- 对于在时间维度展开的 RNN，**不同句子的同一分布大概率不同**，所以 Batch Norm 的归一化会失去意义；
- 应用 Batch Norm，每个 step 都需要去保存和计算 batch 统计量，耗时又耗力

因此，出现了在深度神经网络中**更常用、效果更好的层归一化（Layer Norm）**。相较于 Batch Norm **在每一层统计所有样本**的均值和方差，Layer Norm **在每个样本上计算其所有层**的均值和方差，从而使每个样本的分布达到稳定。Layer Norm 的归一化方式其实和 Batch Norm 是完全一样的，只是统计统计量的维度不同。

> [!NOTE]
>
> **Batch Norm和Layer Norm计算统计量的维度不同：**
>
> Batch Norm在每一层统计所有样本的均值和方差
>
> Layer Norm对每个样本统计其所有层的均值和方差

基于上述进行归一化的公式，我们可以简单地实现一个 Layer Norm 层：

```python
class LayerNorm(nn.Module):
    ''' Layer Norm 层'''
    def __init__(self, features, eps=1e-6):   #features为特征维数
        super().__init__()
        #两个向量做逐元素缩放和偏移 （定义属性：缩放参数a_2=γ，以及偏移参数b_2=β）
        #这两个参数允许神经网络在标准化之后，进一步学习适合当前任务的数值尺度和偏移量
        #nn.Parameter()将张量包装成一个可训练参数，Pytorch在训练中通过反向传播对其进行更新
        self.a_2 = nn.Parameter(torch.ones(features))  #创建一个长度为features的全1向量
        self.b_2 = nn.Parameter(torch.zeros(features)) #创建一个长度为features的全0向量
        self.eps = eps
       
	
    def forward(self, x):
        # 在统计每个样本所有维度的值，求均值和方差
        mean = x.mean(-1, keepdim=True) # mean: [bsz, max_len, 1]=[BatchSize B, Sequence Length T, Hidden Dimension H]
        # -1：表示沿着最后一个维度计算均值.这里表示沿512维特征维度计算均值
        # Layer Norm是对每个Token自己的特征维度进行归一化
        # keepdim=True：计算之后保留原来的维度位置，只是将该维度大小变为 1
        
        #方差衡量数据围绕均值的离散程度，开平方得标准差
        #注意，标准 LayerNorm 使用的是总体方差，这里用的却是样本方差
        #改代码的话，var=x.var(-1, keepdim=True, correction=0)
        std = x.std(-1, keepdim=True) # std: [bsz, max_len, 1]
        
        # 标准化并进行可学习的缩放和偏移
        # 注意这里也在最后一个维度发生了广播
        return self.a_2 * (x - mean) / (std + self.eps) + self.b_2
```
<img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261130114512074.png" alt="image-20261130114512074" style="zoom:50%;" />

**关于广播(Broadcasting):**

**两个张量的维度满足广播规则时，PyTorch 会自动扩展维度，使它们能够进行逐元素运算**

前面我们计算得到：

\[ x\in\mathbb{R}^{32\times128\times512} \]

但是：

\[ mean\in\mathbb{R}^{32\times128\times1} \]

而：

\[ a_2,b_2\in\mathbb{R}^{512} \]

为什么下面的运算可以直接进行？

```
self.a_2 * (x - mean) / (std + self.eps) + self.b_2
```

因为 PyTorch 支持广播机制（Broadcasting）。

<img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261130114838110.png" alt="image-20261130114838110" style="zoom:50%;" />

<img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261130114915046.png" alt="image-20261130114915046" style="zoom:50%;" />

注意，在我们上文实现的 Layer Norm 层中，有**两个线性矩阵进行映射**。

### 2.2.4 残差连接

> [!NOTE]
>
> 随着神经网络深度增加，模型训练可能出现**退化问题**。
>
> 假设我们构建一个很深的神经网络：
>
> \[ x_0\rightarrow F_1\rightarrow F_2 \rightarrow F_3\rightarrow\cdots\rightarrow F_N \]
>
> 普通网络中，每一层都必须在上一层输出的基础上继续学习。
>
> **残差连接的思路**是：
>
> 既然直接学习完整的映射 \(H(x)\) 比较困难，那么我们可以**让网络学习一个残差**：
>
> \[ F(x)=H(x)-x \]
>
> 因此：
>
> \[ \boxed{H(x)=x+F(x)} \]
>
> 这里有一个很有意思的性质。
>
> 假设某个网络层不需要对输入进行任何改变，那么：
>
> \[ F(x)=0 \]
>
> 此时：
>
> \[ H(x)=x \]
>
> 网络可以直接保留输入信息，不必强迫每一层都重新学习一个复杂的映射。
>
> 这就是残差连接的基本思想。
>
> 残差连接还有一个非常重要的作用：**改善深层网络中的梯度传播。**
>
> 我们考虑：
>
> \[ y=x+F(x) \]
>
> 对 \(x\) 求导：
>
> \[ \frac{\partial y}{\partial x} = 1+\frac{\partial F(x)}{\partial x} \]
>
> 对于向量和矩阵，严格来说这里的 1 对应单位矩阵 \(I\)。
>
> 因此：
>
> \[ \boxed{ \frac{\partial y}{\partial x} = I+J_F } \]
>
> 其中 \(J_F\) 是函数 \(F\) 的 Jacobian 矩阵。
>
> 关键在于：梯度传播中多出了一条恒等映射路径 \(I\)。
>
> 即使变换分支的梯度比较小，原始输入的直接传递路径仍然能够提供梯度。
>
> 这有助于缓解深层网络的梯度消失问题，使深层网络更容易训练。

由于 Transformer 模型结构较复杂、层数较深，**​为了避免模型退化**，Transformer **采用了残差连接的思想来连接每一个子层**。残差连接，即**下一层的输入不仅是上一层的输出，还包括上一层的输入**。

> [!NOTE]
>
> 残差连接引入后的结构：
>
> \[ \boxed{y=x+F(x)} \]
>
> 也就是说，网络层的输出由两部分组成：
>
> - > [!NOTE]
>   >
>   > 原始输入 \(x\)：直接传递过来。
>
> - 网络变换结果 \(F(x)\)：经过神经网络计算得到。

注意：残差连接使用的是**逐元素相加（Element-wise Addition）**，不是 Concatenation（拼接）。

残差连接允许最底层信息直接传到最高层，让高层专注于残差的学习。

> [!NOTE]
>
> 没看懂上边这句

例如，在 Encoder 中，在第一个**子层**，输入会先进行**层归一化（Layer Norm）**，**然后进入多头自注意力层，其输出会与原输入相加**。在第二个子层也是一样。即：

$$
x = x + MultiHeadSelfAttention(LayerNorm(x))
$$

$$
output = x + FNN(LayerNorm(x))
$$

我们在代码实现中，**通过在层的 forward 计算中加上原值来实现残差连接**：

```python
# 注意力计算
h = x + self.attention.forward(self.attention_norm(x))
# 经过前馈神经网络
out = h + self.feed_forward.forward(self.fnn_norm(h))
```

> [!NOTE]
>
> 解读：
>
> #### 第一行：Residual Connection+Attention
>
> ```python
> h = x + self.attention.forward(self.attention_norm(x))   #这块self.attention_norm其实输入应该是x,x,x
> ```
>
> 我们拆开来看。
>
> **第一步：LayerNorm**
>
> ```
> self.attention_norm(x)
> ```
>
> 对输入 \(x\) 进行层归一化。
>
> 记为：
>
> \[ \widetilde{x}=LayerNorm(x) \]
>
> 这里 LayerNorm 不会改变张量形状。
>
> **第二步：Multi-Head Self-Attention**
>
> ```
> self.attention.forward(...)
> ```
>
> 将归一化后的输入**送入多头自注意力层**。
>
> \[ A=MHA(\widetilde{x}) \]
>
> 它的作用是**让不同 Token 之间进行信息交互**。
>
> **第三步：残差相加**
>
> ```
> h = x + ...
> ```
>
> 最终：
>
> \[ \boxed{ h=x+MHA(LayerNorm(x)) } \]
>
> 注意，这里加的是原始输入 \(x\)，不是归一化后的 \(\widetilde{x}\)。
>
> 这意味着原始信息可以通过残差路径直接传递。
>
> #### **第二行：FNN + Residual Connection**
>
> ```
> out = h + self.feed_forward.forward(self.fnn_norm(h))
> ```
>
> 逻辑与第一行完全类似。
>
> **第一步：LayerNorm**
>
> \[ \widetilde{h}=LayerNorm(h) \]
>
> **第二步：前馈神经网络**
>
> \[ F=FNN(\widetilde{h}) \]
>
> 这里就是我们刚刚学习的 2.2.2 节中的 MLP。
>
> **第三步：残差相加**
>
> \[ \boxed{ out=h+FNN(LayerNorm(h)) } \]
>
> 最终得到 Encoder Layer 的输出。
>
> #### 用数学表达整个过程：
>
> \[ \begin{aligned} h &=x+MHA(LN(x))\\ out&=h+FNN(LN(h)) \end{aligned} \]
>
> 你可以发现，**Encoder Layer** 中实际上存在两次残差连接：
>
> - 第一次：Attention 的输出与输入 \(x\) 相加。
> - 第二次：FNN 的输出与中间结果 \(h\) 相加。
>
> 此处先对输入进行Layer Norm，再将其进行Attention/FNN计算后的结果进行残差连接，称为Pre-LN (Pre-Layer Normalization)
>
> 这种结构称为 **Pre-LN（Pre-Layer Normalization）**

在上文代码中，self.attention_norm 和 self.fnn_norm 都是 LayerNorm 层，self.attention 是注意力层，而 self.feed_forward 是前馈神经网络。



### 2.2.5 Encoder

> [!NOTE]
>
> #### 关键问题：Encoder的输入和输出是什么？
>
> **Encoder将原始输入转化为包含上下文信息的语义表示**
>
> 这也是理解 Encoder 作用的关键。
>
> 假设输入序列为：
>
> > I love machine learning.
>
> 经过 **Tokenizer** 和 **Embedding** 等处理后，会形成一个矩阵：
>
> \[ X_0\in\mathbb{R}^{4\times d} \]
>
> 这里暂时忽略 Batch 维度。
>
> 经过 Encoder：
>
> \[ X_0\rightarrow X_1\rightarrow\cdots\rightarrow X_N \]
>
> 最终：
>
> \[ Z=Encoder(X_0) \]
>
> 其中：
>
> \[ Z\in\mathbb{R}^{4\times d} \]
>
> 注意，Encoder 的输出仍然是一个向量序列，并没有直接生成翻译结果。
>
> 它的作用是将**原始输入转换成包含上下文信息的语义表示**。
>
> 例如，原来的 `bank` 这个词可能具有多种含义。**经过 Self-Attention 后，其表示可以结合周围的 Token，形成更加具体的上下文表示。**
>
> 这些编码结果会在后面的 **Decoder** 中继续使用。

$N × \text{Encoder Layer} →\text{Encoder}$

<img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261130210218429.png" alt="image-20261130210218429" style="zoom:50%;" />


在实现上述组件之后，我们可以搭建起 Transformer 的 Encoder。**Encoder 由 N 个 Encoder Layer 组成**，**每一个 Encoder Layer 包括一个注意力层和一个前馈神经网络**。因此，我们可以首先实现一个 Encoder Layer：

```python
class EncoderLayer(nn.Module):
  '''Encoder层'''
    def __init__(self, args):   #注意，此处args是一个Python配置对象(ModelArgs实例)，即一个集中存放模型超参数的对象，而不是结构体数组
        super().__init__()
        # 一个 Layer 中有两个 LayerNorm，分别在 Attention 之前和 MLP 之前
        self.attention_norm = LayerNorm(args.n_embd)   #此处n_embd用于指定LayerNorm的特征维度
        # Encoder不需要掩码(因为使用双向 Self-Attention，不需要屏蔽未来 Token)，传入 is_causal=False
        self.attention = MultiHeadAttention(args, is_causal=False)
        self.fnn_norm = LayerNorm(args.n_embd)
        self.feed_forward = MLP(args.dim, args.dim, args.dropout)   #这里是个类，MLP类里面有.forward方法：def forward(self, x): return self.dropout(self.w2(F.relu(self.w1(x))))

    def forward(self, x):
        # Layer Norm
        norm_x = self.attention_norm(x)
        # 自注意力（第一次残差连接）
        h = x + self.attention.forward(norm_x, norm_x, norm_x)
        # 经过前馈神经网络
        out = h + self.feed_forward.forward(self.fnn_norm(h))
        return out
```

> [!NOTE]
>
> #### 关于args
>
> 例如，可以把它想象成：
>
> ```Python
> class ModelArgs:
>     def __init__(self):
>         self.n_embd = 512
>         self.dim = 512
>         self.dropout = 0.1
>         self.n_heads = 8
>         self.n_layer = 6
> ```
>
> 于是：
>
> ```python
> args.n_embd   # 访问 n_embd 属性，得到 512
> args.dim      # 访问 dim 属性，得到 512
> args.dropout  # 访问 dropout 属性，得到 0.1
> ```
>
> 这里的 `.` 是 Python 的**对象属性访问符号**。

然后我们搭建一个 Encoder，**由 N 个 Encoder Layer 组成**，在**最后会加入一个 Layer Norm 实现规范化**：

```python
class Encoder(nn.Module):
    '''Encoder 块'''
    def __init__(self, args):
        super(Encoder, self).__init__() 
        # 一个 Encoder 由 N 个 Encoder Layer 组成
        self.layers = nn.ModuleList([EncoderLayer(args) for _ in range(args.n_layer)])
        #循环执行args.n_layer次，创建对应个数的EncoderLayer
        self.norm = LayerNorm(args.n_embd)  #这个LayerNorm定义在整个Encoder模块中，负责对经过所有EncoderLayer处理后的结果进行最后一次归一化

    def forward(self, x):      #依次通过N层
        "分别通过 N 层 Encoder Layer"
        for layer in self.layers:    #刚才创建的self.layers
            x = layer(x)
        return self.norm(x)     #最后一次LayerNorm
```

> [!NOTE]
>
> **为什么要使用** `nn.ModuleList`**，而不是普通 Python List？**
>
> 因为 `ModuleList` 能够让 PyTorch 正确识别和管理其中的子模块。
>
> 例如：
>
> - 自动注册子模块中的可训练参数。
> - 支持 `model.parameters()` 获取这些参数。
> - 支持模型保存和加载。
> - 支持 `.to(device)` 等设备迁移操作。
>
> 另外，这六个 EncoderLayer 是分别创建的，因此它们的参数是独立的，并不共享权重
>
> <img src="C:\Users\胡天悦\AppData\Roaming\Typora\typora-user-images\image-20261130220108072.png" alt="image-20261130220108072" style="zoom:67%;" />通过 Encoder 的输出，就是输入进行编码之后的结果。

> [!NOTE]
>
> #### for: x=layer(x)
>
> 这里就是依次执行刚才定义的多个 EncoderLayer。
>
> 假设：
>
> \[ X_0\rightarrow EncoderLayer_1 \]
>
> 得到：
>
> \[ X_1=EncoderLayer_1(X_0) \]
>
> 继续：
>
> \[ X_2=EncoderLayer_2(X_1) \]
>
> 以此类推：
>
> \[ X_N=EncoderLayer_N(X_{N-1}) \]
>
> 最后：
>
> ```
> return self.norm(x)
> ```
>
> 得到：
>
> \[ \boxed{ EncoderOutput=LayerNorm(X_N) } \]

### 2.2.6 Decoder

类似的，我们也可以先搭建 **Decoder Layer**，再将 N 个 Decoder Layer 组装为 Decoder。但是和 Encoder 不同的是，Decoder 由**两个注意力层和一个前馈神经网络**组成。第一个注意力层是一个**掩码自注意力层**，即使用 Mask 的注意力计算，**保证每一个 token 只能使用该 token 之前及对于自身的注意力分数**；

> [!NOTE]
>
> 我们引入一个上三角掩码：
>
> \[ M= \begin{bmatrix} 0&-\infty&-\infty&-\infty\\ 0&0&-\infty&-\infty\\ 0&0&0&-\infty\\ 0&0&0&0 \end{bmatrix} \]
>
> 将其加到注意力分数矩阵：
>
> \[ S'=S+M \]
>
> 然后进行 Softmax：
>
> \[ Attention(Q,K,V) = Softmax\left( \frac{QK^T}{\sqrt{d_k}}+M \right)V \]
>
> 由于：
>
> \[ e^{-\infty}=0 \]
>
> 被 Mask 的位置经过 Softmax 后，注意力权重就变成了 0

第二个注意力层是一个**多头注意力层**，**该层将使用第一个注意力层的输出作为 query，使用 Encoder 的输出作为 key 和 value，来计算注意力分数**。

> [!NOTE]
>
> #### **为什么需要 Cross-Attention？**
>
> 我们先回到机器翻译任务。
>
> Encoder 接收：
>
> ```
> 今天天气真好
> ```
>
> 经过多层 EncoderLayer，得到编码结果：
>
> \[ Z=Encoder(X) \]
>
> 假设：
>
> \[ Z\in\mathbb{R}^{T_s\times d} \]
>
> 这里 \(T_s\) 是源序列长度。
>
> Decoder 则负责生成：
>
> ```
> Today is a good day.
> ```
>
> **在生成每一个英文 Token 时，Decoder 都需要参考 Encoder 对中文输入的理解**。
>
> 因此，我们需要让 Decoder 能够直接访问 Encoder 的输出
>
> 在普通 Self-Attention 中：
>
> \[ Q=XW_Q,\quad K=XW_K,\quad V=XW_V \]
>
> Q、K、V 都来自同一个输入序列。
>
> 而在 Cross-Attention 中：
>
> \[ \boxed{ Q=X_DW_Q } \]
>
> \[ \boxed{ K=ZW_K } \]
>
> \[ \boxed{ V=ZW_V } \]
>
> 其中：
>
> - \(X_D\)：Decoder 当前的隐藏状态。
> - \(Z\)：Encoder 的最终输出。

> [!NOTE]
>
> #### Q, K, V 的来源
>
> | Attention 类型                | Q       | K       | V       |
> | ----------------------------- | ------- | ------- | ------- |
> | Encoder Self-Attention        | Encoder | Encoder | Encoder |
> | Decoder Masked Self-Attention | Decoder | Decoder | Decoder |
> | Decoder Cross-Attention       | Decoder | Encoder | Encoder |

> [!NOTE]
>
> #### **从张量维度理解 Cross-Attention**（目前还没看懂）
>
> 我们用一个具体例子。
>
> 假设：
>
> - Encoder 输入序列长度：\(T_s=8\)
> - Decoder 输入序列长度：\(T_t=5\)
> - 模型维度：\(d=512\)
> - Attention Head 数量：\(H=8\)
> - 每个 Head 维度：\(d_h=64\)
>
> 那么：
>
> \[ Z\in\mathbb{R}^{B\times8\times512} \]
>
> \[ X_D\in\mathbb{R}^{B\times5\times512} \]
>
> 经过线性变换、拆分多头后：
>
> | 张量 | Shape          |
> | ---- | -------------- |
> | Q    | \((B,8,5,64)\) |
> | K    | \((B,8,8,64)\) |
> | V    | \((B,8,8,64)\) |
>
> 注意力分数：
>
> \[ QK^T \]
>
> 对应的矩阵维度：
>
> \[ (B,8,5,64) \times (B,8,64,8) \]
>
> 得到：
>
> \[ \boxed{(B,8,5,8)} \]
>
> 这里出现了一个很有意思的现象：
>
> **Cross-Attention 的注意力分数矩阵不再是方阵。**
>
> 它的两个序列维度分别是：
>
> - 5：Decoder 的目标序列长度。
> - 8：Encoder 的源序列长度。
>
> 这意味着 Decoder 中的每个 Token，都可以对 Encoder 的全部 8 个 Token 计算注意力权重。
>
> 最终与 V 相乘：
>
> \[ (B,8,5,8)\times(B,8,8,64) \]
>
> 得到：
>
> \[ (B,8,5,64) \]
>
> 合并多头后：
>
> \[ \boxed{Output\in\mathbb{R}^{B\times5\times512}} \]
>
> 你会发现，Cross-Attention 的输出长度仍然是 Decoder 的长度。
>
> 这是因为 Q 来自 Decoder，输出的每一个位置都对应一个 Decoder Token。

最后，再经过**前馈神经网络**：

```python
class DecoderLayer(nn.Module):
  '''解码层'''
    def __init__(self, args):
        super().__init__()
        # 一个 Layer 中有三个 LayerNorm，分别在 Mask Attention 之前、Self Attention 之前和 MLP 之前
        self.attention_norm_1 = LayerNorm(args.n_embd)
        # Decoder 的第一个部分是 Mask Attention，传入 is_causal=True
        self.mask_attention = MultiHeadAttention(args, is_causal=True)
        self.attention_norm_2 = LayerNorm(args.n_embd)
        # Decoder 的第二个部分Cross-Attention（交叉注意力），传入 is_causal=False，因为Encoder的输出是完整的源序列表示，Decoder可以访问该序列的所有位置
        self.attention = MultiHeadAttention(args, is_causal=False)
        self.ffn_norm = LayerNorm(args.n_embd)
        # 第三个部分是 MLP
        self.feed_forward = MLP(args.dim, args.dim, args.dropout)   #这里赋值的是MLP类

    def forward(self, x, enc_out):
        # Layer Norm
        norm_x = self.attention_norm_1(x)   
        # 掩码自注意力
        x = x + self.mask_attention.forward(norm_x, norm_x, norm_x)  #残差连接
        # 多头注意力（交叉注意力）
        norm_x = self.attention_norm_2(x)
        h = x + self.attention.forward(norm_x, enc_out, enc_out)  #残差连接
        # 经过前馈神经网络
        out = h + self.feed_forward.forward(self.ffn_norm(h))  #残差连接
        return out
```

然后同样的，我们搭建一个 Decoder 块：

```python
class Decoder(nn.Module):
    '''解码器'''
    def __init__(self, args):
        super(Decoder, self).__init__() 
        # 一个 Decoder 由 N 个 Decoder Layer 组成
        self.layers = nn.ModuleList([DecoderLayer(args) for _ in range(args.n_layer)])
        self.norm = LayerNorm(args.n_embd)    #这个LayerNorm定义在整个Decoder模块中，负责对经过所有EncoderLayer处理后的结果进行最后一次归一化

    def forward(self, x, enc_out):   #和Encoder相比，每个DecoderLayer接收两个输入，一个是Encoder的输出，一个是上一个DecoderLayer的输出
        "Pass the input (and mask) through each layer in turn."
        for layer in self.layers:
            x = layer(x, enc_out)
        return self.norm(x)           #最后的一个层归一化
```

完成上述 Encoder、Decoder 的搭建，就完成了 Transformer 的核心部分，接下来将 Encoder、Decoder 拼接起来再加入 Embedding 层就可以搭建出完整的 Transformer 模型啦。

> [!NOTE]
>
> 有点不太理解，**为什么一个Class内部先定义Attribute后，这个属性能够直接被同类下的Method使用**？
>
> 比如：
>
> ```python
> class DecoderLayer(nn.Module):
>   '''解码层'''
>     def __init__(self, args):
>         super().__init__()
>         self.attention_norm_1 = LayerNorm(args.n_embd)
>         
>     def forward(self, x, enc_out):
>         norm_x = self.attention_norm_1(x) 
> ```
>
> 1

> [!NOTE]
>
> #### **一个值得注意的实现问题：当前 Attention 代码存在维度限制**
>
> 这里我对照了你 fork 中 2.1.6 的 `MultiHeadAttention.forward()`，发现一个比较重要的问题。
>
> 你之前的代码是：
>
> ```python
> bsz, seqlen, _ = q.shape
> 
> xq = self.wq(q)
> xk = self.wk(k)
> xv = self.wv(v)
> 
> xq = xq.view(bsz, seqlen, self.n_heads, self.head_dim)
> xk = xk.view(bsz, seqlen, self.n_heads, self.head_dim)
> xv = xv.view(bsz, seqlen, self.n_heads, self.head_dim)
> ```
>
> 问题出在这里：
>
> ```
> bsz, seqlen, _ = q.shape
> ```
>
> 它只获取了 Q 的序列长度，却把同一个 `seqlen` 用于 Q、K、V 的维度变换。
>
> 但 Cross-Attention 中：
>
> \[ Q\in\mathbb{R}^{B\times T_t\times d} \]
>
> \[ K,V\in\mathbb{R}^{B\times T_s\times d} \]
>
> 一般情况下：
>
> \[ T_t\neq T_s \]
>
> 因此，原代码在源序列长度与目标序列长度不相等时，可能直接出现 `view` 维度错误。
>
> 建议改成：
>
> ```python
> bsz, q_len, _ = q.shape
> _, k_len, _ = k.shape
> _, v_len, _ = v.shape
> 
> xq = self.wq(q).view(
>     bsz, q_len, self.n_heads, self.head_dim
> )
> 
> xk = self.wk(k).view(
>     bsz, k_len, self.n_heads, self.head_dim
> )
> 
> xv = self.wv(v).view(
>     bsz, v_len, self.n_heads, self.head_dim
> )
> 
> xq = xq.transpose(1, 2)
> xk = xk.transpose(1, 2)
> xv = xv.transpose(1, 2)
> ```
>
> 后面的注意力计算也需要相应调整，最终合并多头时使用 `q_len`

## 2.3 搭建一个 Transformer

在前两章，我们分别深入剖析了 Attention 机制和 Transformer 的核心——Encoder、Decoder 结构，接下来，我们就可以基于上一章实现的组件，搭建起一个完整的 Transformer 模型。

### 2.3.1 Embedding 层

正如我们在第一章所讲过的，在 NLP 任务中，我们往往需要将自然语言的输入转化为机器可以处理的向量。在深度学习中，承担这个任务的组件就是 Embedding 层。

Embedding 层其实是一个存储固定大小的词典的嵌入向量查找表。也就是说，在输入神经网络之前，我们往往会先让自然语言输入通过分词器 tokenizer，分词器的作用是把自然语言输入切分成 token 并转化成一个固定的 index。例如，如果我们将词表大小设为 4，输入“我喜欢你”，那么，分词器可以将输入转化成：

```
input: 我
output: 0

input: 喜欢
output: 1

input：你
output: 2
```

当然，在实际情况下，tokenizer 的工作会比这更复杂。例如，分词有多种不同的方式，可以切分成词、切分成子词、切分成字符等，而词表大小则往往高达数万数十万。此处我们不赘述 tokenizer 的详细情况，在后文会详细介绍大模型的 tokenizer 是如何运行和训练的。

因此，Embedding 层的输入往往是一个形状为 （batch_size，seq_len，1）的矩阵，第一个维度是一次批处理的数量，第二个维度是自然语言序列的长度，第三个维度则是 token 经过 tokenizer 转化成的 index 值。例如，对上述输入，Embedding 层的输入会是：

```
[[[0],[1],[2]]]
```

其 batch_size 为1，seq_len 为3，转化出来的 index 如上。

而 Embedding 内部其实是一个可训练的（Vocab_size，embedding_dim）的权重矩阵，词表里的每一个值，都对应一行维度为 embedding_dim 的向量。对于输入的值，会对应到这个词向量，然后拼接成（batch_size，seq_len，embedding_dim）的矩阵输出。

上述实现并不复杂，我们可以直接使用 torch 中的 Embedding 层：

```python
self.tok_embeddings = nn.Embedding(args.vocab_size, args.dim)
```

### 2.3.2 位置编码

注意力机制可以实现良好的并行计算，但同时，其注意力计算的方式也导致序列中相对位置的丢失。在 RNN、LSTM 中，输入序列会沿着语句本身的顺序被依次递归处理，因此输入序列的顺序提供了极其重要的信息，这也和自然语言的本身特性非常吻合。

但从上文对注意力机制的分析我们可以发现，在注意力机制的计算过程中，对于序列中的每一个 token，其他各个位置对其来说都是平等的，即“我喜欢你”和“你喜欢我”在注意力机制看来是完全相同的，但无疑这是注意力机制存在的一个巨大问题。因此，为使用序列顺序信息，保留序列中的相对位置信息，Transformer 采用了位置编码机制，该机制也在之后被多种模型沿用。

位置编码，即根据序列中 token 的相对位置对其进行编码，再将位置编码加入词向量编码中。位置编码的方式有很多，Transformer 使用了正余弦函数来进行位置编码（绝对位置编码Sinusoidal），其编码方式为：

$$
PE(pos, 2i) = sin(pos/10000^{2i/d_{model}})\\
PE(pos, 2i+1) = cos(pos/10000^{2i/d_{model}})
$$

上式中，pos 为 token 在句子中的位置，2i 和 2i+1 则指示了位置编码向量的维度索引是奇数还是偶数，从上式中我们可以看出对于奇数维度和偶数维度，Transformer 采用了不同的函数进行编码。

我们以一个简单的例子来说明位置编码的计算过程：假如我们输入的是一个长度为 4 的句子"I like to code"，我们可以得到下面的词向量矩阵 $\rm x$ ，其中每一行代表的就是一个词向量， $\rm x_0=[0.1,0.2,0.3,0.4]$ 对应的就是“I”的词向量，它的pos就是为0，以此类推，第二行代表的是“like”的词向量，它的pos就是1：

$$
\rm x = \begin{bmatrix} 
0.1 & 0.2 & 0.3 & 0.4 \\   
0.2 & 0.3 & 0.4 & 0.5 \\    
0.3 & 0.4 & 0.5 & 0.6 \\    
0.4 & 0.5 & 0.6 & 0.7
\end{bmatrix}
$$

则经过位置编码后的词向量为：

$$
\rm x_{PE} = \begin{bmatrix} 
0.1 & 0.2 & 0.3 & 0.4 \\     
0.2 & 0.3 & 0.4 & 0.5 \\    
0.3 & 0.4 & 0.5 & 0.6 \\     
0.4 & 0.5 & 0.6 & 0.7 
\end{bmatrix} + \begin{bmatrix}
\sin(\frac{0}{10000^0}) & \cos(\frac{0}{10000^0}) & \sin(\frac{0}{10000^{2/4}}) & \cos(\frac{0}{10000^{2/4}}) \\ 
\sin(\frac{1}{10000^0}) & \cos(\frac{1}{10000^0}) & \sin(\frac{1}{10000^{2/4}}) & \cos(\frac{1}{10000^{2/4}}) \\ 
\sin(\frac{2}{10000^0}) & \cos(\frac{2}{10000^0}) & \sin(\frac{2}{10000^{2/4}}) & \cos(\frac{2}{10000^{2/4}}) \\ 
\sin(\frac{3}{10000^0}) & \cos(\frac{3}{10000^0}) & \sin(\frac{3}{10000^{2/4}}) & \cos(\frac{3}{10000^{2/4}}) 
\end{bmatrix} = \begin{bmatrix} 
0.1 & 1.2 & 0.3 & 1.4 \\ 
1.041 & 0.84 & 0.41 & 1.49 \\ 
1.209 & -0.016 & 0.52 & 1.59 \\ 
0.541 & -0.489 & 0.895 & 1.655 
\end{bmatrix}
$$

我们可以使用如下的代码来获取上述例子的位置编码：
```python
import numpy as np
import matplotlib.pyplot as plt
def PositionEncoding(seq_len, d_model, n=10000):
    P = np.zeros((seq_len, d_model))
    for k in range(seq_len):
        for i in np.arange(int(d_model/2)):
            denominator = np.power(n, 2*i/d_model)
            P[k, 2*i] = np.sin(k/denominator)
            P[k, 2*i+1] = np.cos(k/denominator)
    return P

P = PositionEncoding(seq_len=4, d_model=4, n=100)
print(P)
```

```python
[[ 0.          1.          0.          1.        ]
 [ 0.84147098  0.54030231  0.09983342  0.99500417]
 [ 0.90929743 -0.41614684  0.19866933  0.98006658]
 [ 0.14112001 -0.9899925   0.29552021  0.95533649]]
```

这样的位置编码主要有两个好处：

1. 使 PE 能够适应比训练集里面所有句子更长的句子，假设训练集里面最长的句子是有 20 个单词，突然来了一个长度为 21 的句子，则使用公式计算的方法可以计算出第 21 位的 Embedding。
2. 可以让模型容易地计算出相对位置，对于固定长度的间距 k，PE(pos+k) 可以用 PE(pos) 计算得到。因为 Sin(A+B) = Sin(A)Cos(B) + Cos(A)Sin(B), Cos(A+B) = Cos(A)Cos(B) - Sin(A)Sin(B)。

我们也可以通过严谨的数学推导证明该编码方式的优越性。原始的 Transformer Embedding 可以表示为：

$$
\begin{equation}f(\cdots,\boldsymbol{x}_m,\cdots,\boldsymbol{x}_n,\cdots)=f(\cdots,\boldsymbol{x}_n,\cdots,\boldsymbol{x}_m,\cdots)\end{equation}
$$

很明显，这样的函数是不具有不对称性的，也就是无法表征相对位置信息。我们想要得到这样一种编码方式：

$$
\begin{equation}\tilde{f}(\cdots,\boldsymbol{x}_m,\cdots,\boldsymbol{x}_n,\cdots)=f(\cdots,\boldsymbol{x}_m + \boldsymbol{p}_m,\cdots,\boldsymbol{x}_n + \boldsymbol{p}_n,\cdots)\end{equation}
$$

这里加上的 $p_m$， $p_n$ 就是位置编码。接下来我们将 $f(...,x_m+p_m,...,x_n+p_n)$ 在 m,n 两个位置上做泰勒展开：

$$
\begin{equation}\tilde{f}\approx f + \boldsymbol{p}_m^{\top} \frac{\partial f}{\partial \boldsymbol{x}_m} + \boldsymbol{p}_n^{\top} \frac{\partial f}{\partial \boldsymbol{x}_n} + \frac{1}{2}\boldsymbol{p}_m^{\top} \frac{\partial^2 f}{\partial \boldsymbol{x}_m^2}\boldsymbol{p}_m + \frac{1}{2}\boldsymbol{p}_n^{\top} \frac{\partial^2 f}{\partial \boldsymbol{x}_n^2}\boldsymbol{p}_n + \underbrace{\boldsymbol{p}_m^{\top} \frac{\partial^2 f}{\partial \boldsymbol{x}_m \partial \boldsymbol{x}_n}\boldsymbol{p}_n}_{\boldsymbol{p}_m^{\top} \boldsymbol{\mathcal{H}} \boldsymbol{p}_n}\end{equation}
$$

可以看到第1项与位置无关，2～5项仅依赖单一位置，第6项（f 分别对 m、n 求偏导）与两个位置有关，所以我们希望第六项（ $p_m^THp_n$ ）表达相对位置信息，即求一个函数 g 使得:

$$
p_m^THp_n = g(m-n)
$$

我们假设 $H$ 是一个单位矩阵，则：

$$
p_m^THp_n = p_m^Tp_n = \langle\boldsymbol{p}_m, \boldsymbol{p}_n\rangle = g(m-n)
$$

通过将向量 [x,y] 视为复数 x+yi，基于复数的运算法则构建方程:

$$
\begin{equation}\langle\boldsymbol{p}_m, \boldsymbol{p}_n\rangle = \text{Re}[\boldsymbol{p}_m \boldsymbol{p}_n^*]\end{equation}
$$

再假设存在复数 $q_{m-n}$ 使得：

$$
\begin{equation}\boldsymbol{p}_m \boldsymbol{p}_n^* = \boldsymbol{q}_{m-n}\end{equation}
$$

使用复数的指数形式求解这个方程，得到二维情形下位置编码的解：

$$
\begin{equation}\boldsymbol{p}_m = e^{\text{i}m\theta}\quad\Leftrightarrow\quad \boldsymbol{p}_m=\begin{pmatrix}\cos m\theta \\ \sin m\theta\end{pmatrix}\end{equation}
$$

由于内积满足线性叠加性，所以更高维的偶数维位置编码，我们可以表示为多个二维位置编码的组合：

$$
\begin{equation}\boldsymbol{p}_m = \begin{pmatrix}e^{\text{i}m\theta_0} \\ e^{\text{i}m\theta_1} \\ \vdots \\ e^{\text{i}m\theta_{d/2-1}}\end{pmatrix}\quad\Leftrightarrow\quad \boldsymbol{p}_m=\begin{pmatrix}\cos m\theta_0 \\ \sin m\theta_0 \\ \cos m\theta_1 \\ \sin m\theta_1 \\ \vdots \\ \cos m\theta_{d/2-1} \\ \sin m\theta_{d/2-1}  \end{pmatrix}\end{equation}
$$

再取 $\theta_i = 10000^{-2i/d}$（该形式可以使得随着|m−n|的增大，⟨pm,pn⟩有着趋于零的趋势，这一点可以通过对位置编码做积分来证明，而 base 取为 10000 是实验结果），就得到了上文的编码方式。

当 $H$ 不是一个单位矩阵时，因为模型的 Embedding 层所形成的 d 维向量之间任意两个维度的相关性比较小，满足一定的解耦性，我们可以将其视作对角矩阵，那么使用上述编码：

$$
\begin{equation}\boldsymbol{p}_m^{\top} \boldsymbol{\mathcal{H}} \boldsymbol{p}_n=\sum_{i=1}^{d/2} \boldsymbol{\mathcal{H}}_{2i,2i} \cos m\theta_i \cos n\theta_i + \boldsymbol{\mathcal{H}}_{2i+1,2i+1} \sin m\theta_i \sin n\theta_i\end{equation}
$$

通过积化和差：

$$
\begin{equation}\sum_{i=1}^{d/2} \frac{1}{2}\left(\boldsymbol{\mathcal{H}}_{2i,2i} + \boldsymbol{\mathcal{H}}_{2i+1,2i+1}\right) \cos (m-n)\theta_i + \frac{1}{2}\left(\boldsymbol{\mathcal{H}}_{2i,2i} - \boldsymbol{\mathcal{H}}_{2i+1,2i+1}\right) \cos (m+n)\theta_i \end{equation}
$$

说明该编码仍然可以表示相对位置。

上述​编码结果，如图2.6所示：

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/2-figures/3-0.png" alt="图片描述" width="90%"/>
  <p>图2.6 编码结果</p>
</div>


基于上述原理，我们实现一个​位置编码层：

```python

class PositionalEncoding(nn.Module):
    '''位置编码模块'''

    def __init__(self, args):
        super(PositionalEncoding, self).__init__()
        # Dropout 层
        # self.dropout = nn.Dropout(p=args.dropout)

        # block size 是序列的最大长度
        pe = torch.zeros(args.block_size, args.n_embd)
        position = torch.arange(0, args.block_size).unsqueeze(1)
        # 计算 theta
        div_term = torch.exp(
            torch.arange(0, args.n_embd, 2) * -(math.log(10000.0) / args.n_embd)
        )
        # 分别计算 sin、cos 结果
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        # 将位置编码加到 Embedding 结果上
        x = x + self.pe[:, : x.size(1)].requires_grad_(False)
        return x
```

### 2.3.3 一个完整的 Transformer

上述所有组件，再按照下图的 Tranfromer 结构拼接起来就是一个完整的 Transformer 模型了，如图2.7所示：

<div align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/happy-llm/main/docs/images/2-figures/3-1.png" alt="图片描述" width="80%"/>
  <p>图2.7 Transformer 模型结构</p>
</div>

但需要注意的是，上图是原论文《Attention is all you need》配图，LayerNorm 层放在了 Attention 层后面，也就是“Post-Norm”结构，但在其发布的源代码中，LayerNorm 层是放在 Attention 层前面的，也就是“Pre Norm”结构。考虑到目前 LLM 一般采用“Pre-Norm”结构（可以使 loss 更稳定），本文在实现时采用“Pre-Norm”结构。

如图，经过 tokenizer 映射后的输出先经过 Embedding 层和 Positional Embedding 层编码，然后进入上一节讲过的 N 个 Encoder 和 N 个 Decoder（在 Transformer 原模型中，N 取为6），最后经过一个线性层和一个 Softmax 层就得到了最终输出。

基于之前所实现过的组件，我们实现完整的 Transformer 模型：

```python
class Transformer(nn.Module):
   '''整体模型'''
    def __init__(self, args):
        super().__init__()
        # 必须输入词表大小和 block size
        assert args.vocab_size is not None
        assert args.block_size is not None
        self.args = args
        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(args.vocab_size, args.n_embd),
            wpe = PositionalEncoding(args),
            drop = nn.Dropout(args.dropout),
            encoder = Encoder(args),
            decoder = Decoder(args),
        ))
        # 最后的线性层，输入是 n_embd，输出是词表大小
        self.lm_head = nn.Linear(args.n_embd, args.vocab_size, bias=False)

        # 初始化所有的权重
        self.apply(self._init_weights)

        # 查看所有参数的数量
        print("number of parameters: %.2fM" % (self.get_num_params()/1e6,))

    '''统计所有参数的数量'''
    def get_num_params(self, non_embedding=False):
        # non_embedding: 是否统计 embedding 的参数
        n_params = sum(p.numel() for p in self.parameters())
        # 如果不统计 embedding 的参数，就减去
        if non_embedding:
            n_params -= self.transformer.wte.weight.numel()
        return n_params

    '''初始化权重'''
    def _init_weights(self, module):
        # 线性层和 Embedding 层初始化为正则分布
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    '''前向计算函数'''
    def forward(self, idx, targets=None):
        # 输入为 idx，维度为 (batch size, sequence length, 1)；targets 为目标序列，用于计算 loss
        device = idx.device
        b, t = idx.size()
        assert t <= self.args.block_size, f"不能计算该序列，该序列长度为 {t}, 最大序列长度只有 {self.args.block_size}"

        # 通过 self.transformer
        # 首先将输入 idx 通过 Embedding 层，得到维度为 (batch size, sequence length, n_embd)
        print("idx",idx.size())
        # 通过 Embedding 层
        tok_emb = self.transformer.wte(idx)
        print("tok_emb",tok_emb.size())
        # 然后通过位置编码
        pos_emb = self.transformer.wpe(tok_emb) 
        # 再进行 Dropout
        x = self.transformer.drop(pos_emb)
        # 然后通过 Encoder
        print("x after wpe:",x.size())
        enc_out = self.transformer.encoder(x)
        print("enc_out:",enc_out.size())
        # 再通过 Decoder
        x = self.transformer.decoder(x, enc_out)
        print("x after decoder:",x.size())

        if targets is not None:
            # 训练阶段，如果我们给了 targets，就计算 loss
            # 先通过最后的 Linear 层，得到维度为 (batch size, sequence length, vocab size)
            logits = self.lm_head(x)
            # 再跟 targets 计算交叉熵
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else:
            # 推理阶段，我们只需要 logits，loss 为 None
            # 取 -1 是只取序列中的最后一个作为输出
            logits = self.lm_head(x[:, [-1], :]) # note: using list [-1] to preserve the time dim
            loss = None

        return logits, loss
```

注意，上述代码除去搭建了整个 Transformer 结构外，我们还额外实现了三个函数：

- get_num_params：用于统计模型的参数量
- _init_weights：用于对模型所有参数进行随机初始化
- forward：前向计算函数

另外，在前向计算函数中，我们对模型使用 pytorch 的交叉熵函数来计算损失，对于不同的损失函数，读者可以查阅 Pytorch 的官方文档，此处就不再赘述了。

经过上述步骤，我们就可以从零“手搓”一个完整的、可计算的 Transformer 模型。限于本书主要聚焦在 LLM，在本章，我们就不再详细讲述如何训练 Transformer 模型了；在后文中，我们将类似地从零“手搓”一个 LLaMA 模型，并手把手带大家训练一个属于自己的 Tiny LLaMA。

**参考文献**

[1] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, Illia Polosukhin. (2023). *Attention Is All You Need.* arXiv preprint arXiv:1706.03762.

[2] Jay Mody 的文章 “An Intuition for Attention”. 来源：https://jaykmody.com/blog/attention-intuition/
