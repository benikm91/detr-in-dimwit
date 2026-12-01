package d2tok.model

import d2tok.*
import deepwit.attention.KVCache
import deepwit.base.AffineLayer
import deepwit.embedder.LearnedAbsolutePositionalInjector
import deepwit.embedder.VocabularyEmbedder
import documentEncoder.DocumentEncoder
import dimwit.*

import scala.language.implicitConversions

/** Document-to-graph model of two word decoders: a [[D2Tok]] writes a record's nodes in words, as
  * d2tok-graph writes them, and a [[RelationshipDecoder]] writes the relationships in words after
  * them, reading the document and every node word as the node decoder carried it.
  */
class D2TokTwin[V: IsFloating](params: D2TokTwin.Params[V]):

  /** The model of the nodes, whose encoding of the document the relationships read too. */
  val nodes = D2Tok(params.nodes)

  private val embedWord = VocabularyEmbedder(params.relationships.words)
  private val wordPosition = LearnedAbsolutePositionalInjector(params.relationships.positions)
  private val decoder = RelationshipDecoder(params.relationships.decoder)
  private val nextWord = AffineLayer(params.relationships.head)

  /** The scores of every node word, read from the node words `readNodes` up to it; and of every
    * relationship word, read from the relationship words `readRelationships` up to it and the first
    * `nodeWordCount` node words, their end among them.
    */
  def logits(
      document: Tensor3[Width, Height, Channel, V],
      readNodes: Tensor1[Token, Int32],
      nodeWordCount: Tensor0[Int32],
      readRelationships: Tensor1[Token, Int32]
  ): (Tensor2[Token, Word, V], Tensor2[Token, Word, V]) =
    val encoded = nodes.encodeDocument(document)
    val carried = nodes.carried(encoded, readNodes)
    (nodes.scored(carried), related(encoded, carried, nodeWordCount, readRelationships).vmap(Axis[Token])(nextWord))

  /** Every relationship word the relationship decoder reads, `readRelationships`, as it carries it,
    * having read the words before it, the `encodedDocument` and the first `nodeWordCount` node words
    * the node decoder `carried`.
    */
  def related(encodedDocument: Tensor2[Patch, Embedding, V], carried: Tensor2[Token, Embedding, V], nodeWordCount: Tensor0[Int32], readRelationships: Tensor1[Token, Int32]): Tensor2[Token, Embedding, V] =
    decoder(encodedDocument, asNodeWords(carried), readableNodeWords(carried, nodeWordCount), wordPosition(readRelationships.vmap(Axis[Token])(embedWord)))

  private def asNodeWords(carried: Tensor2[Token, Embedding, V]): Tensor2[NodeToken, Embedding, V] =
    carried.relabel(Axis[Token] -> Axis[NodeToken])

  /** The node words the relationships read: the positions of the node decoder up to the one that
    * read the last of the first `nodeWordCount` words. The ones after it read nothing the record says.
    */
  def readableNodeWords(carried: Tensor2[Token, Embedding, V], nodeWordCount: Tensor0[Int32]): Tensor1[NodeToken, Bool] =
    Tensor1(Axis[NodeToken]).fromRange(0 until carried.shape(Axis[Token])) <=! (nodeWordCount - 1)

  // Writing the relationships down one at a time, as [[D2Tok]] writes the nodes.

  /** The document and the node words the node decoder `carried`, as every relationship step reads them. */
  def read(encodedDocument: Tensor2[Patch, Embedding, V], carried: Tensor2[Token, Embedding, V]): List[RelationshipSources[V]] =
    decoder.read(encodedDocument, asNodeWords(carried))

  /** The relationship decoder before any word is written. */
  def nothingWritten(tokens: AxisExtent[Token]): List[KVCache[Token, V]] =
    decoder.nothingWritten(tokens)

  /** The scores of the relationship word at `position`, reading `previous`, the words `written`
    * before it and the node words that are `readable`; and `written` with the position among them.
    */
  def answerAt(sources: List[RelationshipSources[V]], readable: Tensor1[NodeToken, Bool], written: List[KVCache[Token, V]], position: Tensor0[Int32], previous: Tensor0[Int32]): (Tensor1[Word, V], List[KVCache[Token, V]]) =
    val (answered, nowWritten) = decoder.decode(sources, readable, written, position, wordPosition.injectAt(position)(embedWord(previous)))
    (nextWord(answered), nowWritten)

object D2TokTwin:

  case class Params[V](
      nodes: D2Tok.Params[V],
      relationships: RelationshipParams[V]
  )

  case class RelationshipParams[V](
      decoder: RelationshipDecoder.Params[Embedding, V],
      words: VocabularyEmbedder.Params[Word, Embedding, V],
      positions: LearnedAbsolutePositionalInjector.Params[Token, Embedding, V],
      head: AffineLayer.Params[Embedding, Word, V]
  )

  object Params:

    given tensorTree: TensorTree[Params[Float32]] = TensorTree.derived
    given tree: TreeOf[Params[Float32], Float32] = TreeOf.derived

    /** @param words How many words the vocabulary holds, which both decoders write in.
      * @param nodeTokens How many words the most nodes of the data are written in, their end among them.
      * @param relationshipTokens How many words the most relationships are written in, their end among them.
      */
    def init(numLayers: Int, numHeads: Int, embedding: Int, words: Int, nodeTokens: Int, relationshipTokens: Int, key: Key): Params[Float32] =
      val (nodeKey, decoderKey, wordKey, positionKey, headKey) = key.splitToTuple(5)
      val embeddingExtent = Axis[Embedding] -> embedding
      val wordExtent = Axis[Word] -> words
      Params(
        nodes = D2Tok.Params.init(numLayers, numHeads, embedding, words, nodeTokens, nodeKey),
        relationships = RelationshipParams(
          decoder = RelationshipDecoder.Params.xavierUniformDepthScaled(numLayers, numHeads, embeddingExtent, Axis[DocumentEncoder.EmbeddingMixed] -> embedding * 4, decoderKey),
          words = VocabularyEmbedder.Params.init(wordExtent, embeddingExtent, wordKey),
          positions = LearnedAbsolutePositionalInjector.Params.lecunNormal(Axis[Token] -> relationshipTokens, embeddingExtent, positionKey),
          head = AffineLayer.Params.init(embeddingExtent, wordExtent, headKey)
        )
      )
