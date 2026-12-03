package d2g.floorplan.model

import d2g.*
import d2g.model.*
import d2s.model.*
import d2s.floorplan.model.D2S
import d2s.floorplan.model.D2S.NodeQueryLogits
import d2s.floorplan.model.NodeHead.NodeLogits
import deepwit.attention.KVCache
import deepwit.base.AffineLayer
import deepwit.embedder.LearnedAbsolutePositionalInjector
import deepwit.embedder.VocabularyEmbedder
import deepwit.init.Init
import EdgeHead.EdgeLogits
import dimwit.*
import syntheticFloorplansDataset.FloorplanClass
import syntheticFloorplansDataset.FloorplanEdges
import syntheticFloorplansDataset.FloorplanRecord
import syntheticFloorplansDataset.FloorplanRelationship
import syntheticFloorplansDataset.FloorplanRelationships

import scala.language.implicitConversions

/** Document-to-graph model: a [[D2S]] for the nodes of a floor plan, and the relationships between
  * them on top.
  *
  * 1. The document (or: image) is embedded by a vision transformer to a sequence of patch embeddings.
  * 2. The graph is predicted in two stages:
  *   a. the nodes based on cross-attenting the document (1), by the [[D2S]], each with its number:
  *      the slot it is written at
  *   b. the relationships based on cross-attenting the document (1) and the nodes (2a), each naming
  *      the two nodes it relates by their numbers.
  */
class D2G[V: IsFloating](params: D2G.Params[V]):

  import D2G.EdgeQueryLogits
  import D2G.Scores

  /** The model of the nodes, which the relationships are written on top of. */
  val set = D2S(params.set)
  val encodeDocument = set.encodeDocument
  val nodeHead = set.nodeHead
  private val numberHead = AffineLayer(params.edges.numbering)

  private val embedEdges = EdgeEmbedder(params.edges.embedder)
  private val edgePosition = LearnedAbsolutePositionalInjector(params.edges.positions)
  private val edgeDecoder = EdgeDecoder(params.edges.decoder)
  val edgeHead = EdgeHead(params.edges.head)

  private val pool = set.pool

  /** What two queries of the pool answer. Queries selected randomly. */
  def logits(document: Tensor3[Width, Height, Channel, V], taken: FloorplanRecord[Node, Edge], asked: Key): Scores[V] =
    val randomQueryIds = Random.permutation(Axis[PoolQuery] -> pool)(asked).slice(Axis[PoolQuery].at(0 until 2))
    predict(encodeDocument(document), taken, randomQueryIds, randomQueryIds)

  /** What every query of the pool answers, in one reading. */
  def logitsPerQuery(encoded: Tensor2[Patch, Embedding, V], taken: FloorplanRecord[Node, Edge]): Scores[V] =
    val allQueryIds = Tensor1(Axis[PoolQuery], VType[Int32]).fromArray(Array.range(0, pool))
    predict(encoded, taken, allQueryIds, allQueryIds)

  /** What each asked query answers at every slot. */
  private def predict(
      encodedDocument: Tensor2[Patch, Embedding, V],
      taken: FloorplanRecord[Node, Edge],
      nodeQueryIds: Tensor1[PoolQuery, Int32],
      edgeQueryIds: Tensor1[PoolQuery, Int32]
  ): Scores[V] =

    val (carriedNodes, answeredNodes) = set.decoded(encodedDocument, taken.nodes, nodeQueryIds)

    val (nodeClass, startX, startY, endX, endY, numbers) =
      answeredNodes.vmap(Axis[PoolQuery]): answered =>
        val scored = nodeHead(answered)
        (scored.nodeClass, scored.startX, scored.startY, scored.endX, scored.endY, answered.vmap(Axis[Node])(numberHead))

    val nodeSource = NodeSource(carriedNodes, !(taken.nodes.nodeClass elementEquals_! FloorplanClass.NoNode.id))
    val (_, answeredEdges) = edgesDecoded(encodedDocument, nodeSource, taken.edges, edgeQueryIds)

    val (relationship, subject, obj) =
      answeredEdges.vmap(Axis[PoolQuery]): answered =>
        val scored = edgeHead(answered)
        (scored.relationship, scored.subject, scored.obj)

    Scores(NodeQueryLogits(nodeClass, startX, startY, endX, endY), numbers, EdgeQueryLogits(relationship, subject, obj))

  /** The taken nodes and the taken relationships as the two decoders carry them, and each asked
    * query of either as its decoder carries it at every slot, before the heads read off what it
    * answers there.
    */
  def decoded(
      encodedDocument: Tensor2[Patch, Embedding, V],
      taken: FloorplanRecord[Node, Edge],
      nodeQueryIds: Tensor1[PoolQuery, Int32],
      edgeQueryIds: Tensor1[PoolQuery, Int32]
  ): (Tensor2[Node, Embedding, V], Tensor3[PoolQuery, Node, Embedding, V], Tensor2[Edge, Embedding, V], Tensor3[PoolQuery, Edge, Embedding, V]) =
    val (carriedNodes, answeringNodes) = set.decoded(encodedDocument, taken.nodes, nodeQueryIds)
    val nodeSource = NodeSource(carriedNodes, !(taken.nodes.nodeClass elementEquals_! FloorplanClass.NoNode.id))
    val (carriedEdges, answeringEdges) = edgesDecoded(encodedDocument, nodeSource, taken.edges, edgeQueryIds)
    (carriedNodes, answeringNodes, carriedEdges, answeringEdges)

  /** The taken relationships between `nodes` as the edge decoder carries them, and each asked query
    * as it carries it at every slot.
    */
  private def edgesDecoded(
      encodedDocument: Tensor2[Patch, Embedding, V],
      nodes: NodeSource[Embedding, V],
      taken: FloorplanEdges[Edge],
      edgeQueryIds: Tensor1[PoolQuery, Int32]
  ): (Tensor2[Edge, Embedding, V], Tensor3[PoolQuery, Edge, Embedding, V]) =
    val takenEdges = edgePosition(embedEdges(taken))
    val queryEdges = params.edges.queries.slice(Axis[PoolQuery].at(edgeQueryIds)) // take queries and broadcast along context
      .vmap(Axis[PoolQuery]): query =>
        edgePosition(query.broadcastTo(takenEdges.shape))
    edgeDecoder.forTraining(encodedDocument, nodes, takenEdges, queryEdges)

  /** Every edge decoder block's keys and values of the encoded document and of the written `nodes`,
    * which every relationship step reads.
    */
  def readForEdges(encodedDocument: Tensor2[Patch, Embedding, V], nodes: NodeSource[Embedding, V]): List[EdgeSources[V]] =
    edgeDecoder.read(encodedDocument, nodes)

  /** The edge decoder before any relationship is taken. */
  def noEdgeTaken(slots: AxisExtent[Edge]): List[KVCache[Edge, V]] =
    edgeDecoder.nothingTaken(slots)

  /** What the pool answers at node `slot`, given the nodes taken before it: a candidate node per
    * query, and the number each would write it down with, in the order of the queries.
    */
  def answerNodeAt(documentCache: List[KVCache[Patch, V]], taken: List[KVCache[Node, V]], slot: Tensor0[Int32]): (NodeLogits[V], Tensor2[Node, NodeNumber, V]) =
    val answering = set.answeringAt(documentCache, taken, slot).relabel(Axis[PoolQuery] -> Axis[Node])
    (nodeHead(answering), answering.vmap(Axis[Node])(numberHead))

  /** Takes `edge`, a record of one relationship, at `slot`, for the slots after it to read. */
  def takeEdge(sources: List[EdgeSources[V]], taken: List[KVCache[Edge, V]], slot: Tensor0[Int32], edge: FloorplanEdges[Edge]): List[KVCache[Edge, V]] =
    edgeDecoder.take(sources, taken, slot, edgePosition.injectAt(slot)(embedEdges(edge).squeeze(Axis[Edge])))

  /** What the pool answers at relationship `slot`, given the relationships taken before it: a
    * candidate relationship per query, in the order of the queries.
    */
  def answerEdgeAt(sources: List[EdgeSources[V]], taken: List[KVCache[Edge, V]], slot: Tensor0[Int32]): EdgeLogits[V] =
    val asked = params.edges.queries.vmap(Axis[PoolQuery])(edgePosition.injectAt(slot))
    edgeHead(edgeDecoder.answer(sources, taken, slot, asked).relabel(Axis[PoolQuery] -> Axis[Edge]))

object D2G:

  /** What every asked query answers: a node and the number it gives it, and a relationship. */
  case class Scores[V](nodes: NodeQueryLogits[V], numbers: Tensor3[PoolQuery, Node, NodeNumber, V], edges: EdgeQueryLogits[V])

  object Scores:

    given tensorTree[V]: TensorTree[Scores[V]] = TensorTree.derived
    given tree[V]: TreeOf[Scores[V], V] = TreeOf.derived

  /** [[EdgeLogits]] at every query slot. */
  case class EdgeQueryLogits[V](
      relationship: Tensor3[PoolQuery, Edge, FloorplanRelationships, V],
      subject: Tensor3[PoolQuery, Edge, NodeNumber, V],
      obj: Tensor3[PoolQuery, Edge, NodeNumber, V]
  ):
    def at(query: Int): EdgeLogits[V] = EdgeLogits(
      relationship.slice(Axis[PoolQuery].at(query)),
      subject.slice(Axis[PoolQuery].at(query)),
      obj.slice(Axis[PoolQuery].at(query))
    )

  object EdgeQueryLogits:

    given tensorTree[V]: TensorTree[EdgeQueryLogits[V]] = TensorTree.derived
    given tree[V]: TreeOf[EdgeQueryLogits[V], V] = TreeOf.derived

  case class Params[V](
      set: D2S.Params[V],
      edges: Params.EdgeParams[V]
  )

  object Params:

    given tensorTree: TensorTree[Params[Float32]] = TensorTree.derived
    given tree: TreeOf[Params[Float32], Float32] = TreeOf.derived

    /** Everything the relationships add to the [[D2S]], the numbers of the nodes among it: the
      * relationships name nodes by them.
      */
    case class EdgeParams[V](
        numbering: AffineLayer.Params[Embedding, NodeNumber, V],
        decoder: EdgeDecoder.Params[Embedding, Embedding, V],
        embedder: EdgeEmbedder.Params[V],
        head: EdgeHead.Params[V],
        queries: Tensor2[PoolQuery, Embedding, V],
        positions: LearnedAbsolutePositionalInjector.Params[Edge, Embedding, V]
    )

    object EdgeParams:

      given tensorTree: TensorTree[EdgeParams[Float32]] = TensorTree.derived
      given tree: TreeOf[EdgeParams[Float32], Float32] = TreeOf.derived

    /** @param nodes  How many nodes of a record the model can hold. One more than the most any
      *               record of the data draws, so that the last prediction embedding has somewhere
      *               to say the nodes have ended.
      * @param edges  The same for the relationships between them.
      * @param queries How many query vectors a slot may be asked with — the pool.
      * @param canvas The width of the drawing, which is how many pixels a coordinate chooses from.
      */
    def init(
        numLayers: Int,
        numHeads: Int,
        embedding: Int,
        nodes: Int,
        edges: Int,
        queries: Int,
        canvas: Int,
        key: Key
    ): Params[Float32] =
      val (setKey, numberingKey, edgeDecoderKey, edgeEmbedderKey, edgeHeadKey, edgeTokenKey, edgePositionKey) = key.splitToTuple(7)

      val embeddingExtent = Axis[Embedding] -> embedding
      val embeddingMixedExtent = Axis[EmbeddingMixed] -> embedding * 4
      val relationshipExtent = Axis[FloorplanRelationships] -> FloorplanRelationship.values.length
      val edgeExtent = Axis[Edge] -> edges
      val numberExtent = Axis[NodeNumber] -> nodes

      val (subjectKey, objKey, relationshipKey, numbersKey) = edgeEmbedderKey.splitToTuple(4)
      val (relationshipHeadKey, subjectHeadKey, objHeadKey) = edgeHeadKey.splitToTuple(3)

      Params(
        set = D2S.Params.init(numLayers, numHeads, embedding, nodes, queries, canvas, setKey),
        edges = EdgeParams(
          numbering = AffineLayer.Params.init(embeddingExtent, numberExtent, numberingKey),
          decoder = EdgeDecoder.Params.xavierUniformDepthScaled(numLayers, numHeads, embeddingExtent, embeddingExtent, embeddingMixedExtent, edgeDecoderKey),
          embedder = EdgeEmbedder.Params(
            relationship = VocabularyEmbedder.Params.init(relationshipExtent, embeddingExtent, relationshipKey),
            numbers = VocabularyEmbedder.Params.init(numberExtent, embeddingExtent, numbersKey),
            subject = AffineLayer.Params.init(embeddingExtent, embeddingExtent, subjectKey),
            obj = AffineLayer.Params.init(embeddingExtent, embeddingExtent, objKey)
          ),
          head = EdgeHead.Params(
            relationship = AffineLayer.Params.init(embeddingExtent, relationshipExtent, relationshipHeadKey),
            subject = AffineLayer.Params.init(embeddingExtent, numberExtent, subjectHeadKey),
            obj = AffineLayer.Params.init(embeddingExtent, numberExtent, objHeadKey)
          ),
          queries = Init.xavierUniform(Axis[PoolQuery] -> queries, embeddingExtent, edgeTokenKey),
          positions = LearnedAbsolutePositionalInjector.Params.lecunNormal(edgeExtent, embeddingExtent, edgePositionKey)
        )
      )
