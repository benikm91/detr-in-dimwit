package d2tok.model

import d2tok.*
import deepwit.attention.AttentionMask
import deepwit.attention.AttentionScore
import deepwit.attention.KVCache
import deepwit.attention.MultiHeadAttention
import deepwit.attention.MultiHeadCausalSelfAttention
import deepwit.attention.MultiHeadCustomAttention
import deepwit.attention.MultiHeadFullAttention
import deepwit.attention.MultiHeadSelfAttention
import deepwit.attention.MultiHeadUnfusedFullAttention
import deepwit.normalization.LayerNorm
import documentEncoder.DocumentEncoder
import documentEncoder.MLPEmbeddingMixer
import dimwit.*
import dimwit.Label as Λ

import scala.language.implicitConversions

/** What every relationship step reads besides the relationship words: the encoded document and the
  * node words, projected once to the keys and values a block's cross-attentions read.
  */
case class RelationshipSources[V](document: KVCache[Patch, V], nodeWords: KVCache[NodeToken, V])

/** A causal transformer over the words of a record's relationships, each reading the words before
  * it, the document, and the words of the record's nodes as a node decoder carried them.
  */
class RelationshipDecoder[Embedding: Λ, V: IsFloating](params: RelationshipDecoder.Params[Embedding, V]):

  private val finalNorm = LayerNorm(params.finalNorm)

  /** The blocks, reading the node words that are `readable`. */
  private def blocks(readable: Tensor1[NodeToken, Bool]) = params.blocks.map(RelationshipDecoderBlock(_, readable))

  def apply(document: Tensor2[Patch, Embedding, V], nodeWords: Tensor2[NodeToken, Embedding, V], readable: Tensor1[NodeToken, Bool], words: Tensor2[Token, Embedding, V]): Tensor2[Token, Embedding, V] =
    blocks(readable)
      .foldLeft(words)((words, block) => block(document, nodeWords, words))
      .vmap(Axis[Token])(finalNorm)

  /** Every block's keys and values of the `document` and the `nodeWords`, which every decoding step reads. */
  def read(document: Tensor2[Patch, Embedding, V], nodeWords: Tensor2[NodeToken, Embedding, V]): List[RelationshipSources[V]] =
    params.blocks.map: block =>
      RelationshipSources(
        KVCache(document.dot(Axis[Embedding])(block.documentAttention.keyWeights), document.dot(Axis[Embedding])(block.documentAttention.valueWeights)),
        KVCache(nodeWords.dot(Axis[Embedding])(block.nodeAttention.keyWeights), nodeWords.dot(Axis[Embedding])(block.nodeAttention.valueWeights))
      )

  /** Every block's keys and values of `tokens` words, before any is written. */
  def nothingWritten(tokens: AxisExtent[Token]): List[KVCache[Token, V]] =
    params.blocks.map(block => KVCache.empty(tokens, block.selfAttention))

  /** The `word` embedding at `position` as [[apply]] would make it, and every block's keys and
    * values with it among them for the positions after it to read.
    */
  def decode(sources: List[RelationshipSources[V]], readable: Tensor1[NodeToken, Bool], written: List[KVCache[Token, V]], position: Tensor0[Int32], word: Tensor1[Embedding, V]): (Tensor1[Embedding, V], List[KVCache[Token, V]]) =
    val (decoded, nowWritten) = blocks(readable).lazyZip(sources).lazyZip(written).foldLeft((word, List.empty[KVCache[Token, V]])):
      case ((word, nowWritten), (block, sources, written)) =>
        val (decoded, withWord) = block.decode(sources, written, position, word)
        (decoded, nowWritten :+ withWord)
    (finalNorm(decoded), nowWritten)

object RelationshipDecoder:

  case class Params[Embedding, V](
      blocks: List[RelationshipDecoderBlock.Params[Embedding, V]],
      finalNorm: LayerNorm.Params[Embedding, V]
  )

  object Params:

    def xavierUniformDepthScaled[Embedding: Λ, V: IsFloating](numBlocks: Int, numHeads: Int, embeddingExtent: AxisExtent[Embedding], embeddingMixedExtent: AxisExtent[DocumentEncoder.EmbeddingMixed], key: Key, vtype: VType[V] = VType[Float32]): Params[Embedding, V] =
      Params(
        blocks = key.split(numBlocks).map(RelationshipDecoderBlock.Params.xavierUniformDepthScaled(numBlocks, numHeads, embeddingExtent, embeddingMixedExtent, _, vtype)).toList,
        finalNorm = LayerNorm.Params.identity(embeddingExtent, vtype)
      )

/** One block of the [[RelationshipDecoder]], in the order of d2g's edge decoder: causal
  * self-attention, then cross-attention onto the encoded document, then onto the `readable` node
  * words, then the embedding mixer, each on its own residual branch.
  */
class RelationshipDecoderBlock[Embedding: Λ, V: IsFloating](
    params: RelationshipDecoderBlock.Params[Embedding, V],
    readable: Tensor1[NodeToken, Bool]
):

  private val selfAttention = MultiHeadCausalSelfAttention(Axis[Token], params.selfAttention)
  private val selfAttentionPreNorm = LayerNorm(params.selfAttentionNorm)
  private val documentAttention = MultiHeadFullAttention(Axis[Patch], Axis[Token], params.documentAttention)
  private val documentAttentionPreNorm = LayerNorm(params.documentAttentionNorm)
  private val readableToEveryWord: AttentionMask[Token, NodeToken] = (words, _) => words.vmap(Axis[Token])(_ => readable)
  private val nodeAttention = MultiHeadCustomAttention[NodeToken, Embedding, Token, Embedding, V](params.nodeAttention, readableToEveryWord, AttentionScore.scaledDotProduct)
  private val nodeAttentionPreNorm = LayerNorm(params.nodeAttentionNorm)
  private val mlp = MLPEmbeddingMixer(params.mlp)
  private val mlpPreNorm = LayerNorm(params.mlpNorm)

  def apply(document: Tensor2[Patch, Embedding, V], nodeWords: Tensor2[NodeToken, Embedding, V], words: Tensor2[Token, Embedding, V]): Tensor2[Token, Embedding, V] =
    val afterSelf = words + selfAttention(words.vmap(Axis[Token])(selfAttentionPreNorm))
    val afterDocument = afterSelf + documentAttention(document, afterSelf.vmap(Axis[Token])(documentAttentionPreNorm))
    val afterNodes = afterDocument + nodeAttention(nodeWords, afterDocument.vmap(Axis[Token])(nodeAttentionPreNorm))
    afterNodes + afterNodes.vmap(Axis[Token])(embedding => mlp(mlpPreNorm(embedding)))

  /** The block applied to the `word` embedding at `position`, reading the words `written` before
    * it, the document and the node words, and `written` with its key and value among them.
    */
  def decode(sources: RelationshipSources[V], written: KVCache[Token, V], position: Tensor0[Int32], word: Tensor1[Embedding, V]): (Tensor1[Embedding, V], KVCache[Token, V]) =
    val (readWritten, withWord) = selfAttention.decode(written, position, selfAttentionPreNorm(word))
    val afterSelf = word + readWritten
    val documentRead = MultiHeadUnfusedFullAttention[Patch, Embedding, Token, Embedding, V](Axis[Patch], Axis[Token], params.documentAttention, AttentionScore.scaledDotProduct)
    val documentQuery = documentAttentionPreNorm(afterSelf).prependAxis(Axis[Token]).dot(Axis[Embedding])(params.documentAttention.queryWeights)
    val patches = Tensor1(Axis[Patch]).fromRange(0 until sources.document.keys.shape(Axis[Patch]))
    val readDocument = documentRead.projectHeads(documentRead.attendAt(documentQuery, sources.document.keys, sources.document.values, position.prependAxis(Axis[Token]), patches))
    val afterDocument = afterSelf + readDocument.squeeze(Axis[Token])
    val nodeQuery = nodeAttentionPreNorm(afterDocument).prependAxis(Axis[Token]).dot(Axis[Embedding])(params.nodeAttention.queryWeights)
    val nodePositions = Tensor1(Axis[NodeToken]).fromRange(0 until sources.nodeWords.keys.shape(Axis[NodeToken]))
    val readNodes = nodeAttention.projectHeads(nodeAttention.attendAt(nodeQuery, sources.nodeWords.keys, sources.nodeWords.values, position.prependAxis(Axis[Token]), nodePositions))
    val afterNodes = afterDocument + readNodes.squeeze(Axis[Token])
    (afterNodes + mlp(mlpPreNorm(afterNodes)), withWord)

object RelationshipDecoderBlock:

  case class Params[Embedding, V](
      selfAttention: MultiHeadSelfAttention.Params[Embedding, V],
      selfAttentionNorm: LayerNorm.Params[Embedding, V],
      documentAttention: MultiHeadAttention.Params[Embedding, Embedding, V],
      documentAttentionNorm: LayerNorm.Params[Embedding, V],
      nodeAttention: MultiHeadAttention.Params[Embedding, Embedding, V],
      nodeAttentionNorm: LayerNorm.Params[Embedding, V],
      mlp: MLPEmbeddingMixer.Params[Embedding, V],
      mlpNorm: LayerNorm.Params[Embedding, V]
  )

  object Params:

    def xavierUniformDepthScaled[Embedding: Λ, V: IsFloating](numBlocks: Int, numHeads: Int, embeddingExtent: AxisExtent[Embedding], embeddingMixedExtent: AxisExtent[DocumentEncoder.EmbeddingMixed], key: Key, vtype: VType[V] = VType[Float32]): Params[Embedding, V] =
      val (selfKey, documentKey, nodeKey, mlpKey) = key.splitToTuple(4)
      Params(
        selfAttention = MultiHeadSelfAttention.Params.xavierUniformDepthScaled(numBlocks, numHeads, embeddingExtent, selfKey, vtype),
        selfAttentionNorm = LayerNorm.Params.identity(embeddingExtent, vtype),
        documentAttention = MultiHeadAttention.Params.xavierUniformDepthScaled(numBlocks, numHeads, embeddingExtent, embeddingExtent, documentKey, vtype),
        documentAttentionNorm = LayerNorm.Params.identity(embeddingExtent, vtype),
        nodeAttention = MultiHeadAttention.Params.xavierUniformDepthScaled(numBlocks, numHeads, embeddingExtent, embeddingExtent, nodeKey, vtype),
        nodeAttentionNorm = LayerNorm.Params.identity(embeddingExtent, vtype),
        mlp = MLPEmbeddingMixer.Params.xavierUniform(embeddingExtent, embeddingMixedExtent, mlpKey, vtype),
        mlpNorm = LayerNorm.Params.identity(embeddingExtent, vtype)
      )
