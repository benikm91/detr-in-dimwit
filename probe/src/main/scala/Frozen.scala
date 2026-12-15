package probe

import d2g.floorplan.config.D2GSetup
import d2g.floorplan.model.D2G
import d2gpointer.floorplan.config.D2GSetup as D2GPointerSetup
import d2gpointer.floorplan.model.D2G as D2GPointer
import d2s.model.PoolQuery
import d2tok.floorplan.train.D2TokTrainState
import d2tok.floorplangraph.config.D2TokGraphSetup
import d2tok.floorplangraph.eval.GraphTranscriber
import d2tok.floorplantwin.Twin
import d2tok.floorplantwin.eval.TwinTranscriber
import d2tok.floorplantwin.train.D2TokTwinTrainState
import d2tok.model.D2Tok
import d2tok.model.D2TokTwin
import deepwit.checkpointing.TensorTreeCheckpointer
import dimwit.*
import dimwit.tensor.Tensor4
import documentEncoder.Channel
import documentEncoder.Height
import documentEncoder.Width
import syntheticFloorplansDataset.FloorplanClass
import syntheticFloorplansDataset.FloorplanEdges
import syntheticFloorplansDataset.FloorplanGraph
import syntheticFloorplansDataset.FloorplanNodes
import syntheticFloorplansDataset.FloorplanRecord
import syntheticFloorplansDataset.FloorplanRecordBatch
import syntheticFloorplansDataset.FloorplanRelationship

/** Which of a frozen model's states the probe reads: its encoder's, those of the decoder that
  * writes the nodes, and those of the decoder that writes the relationships.
  */
enum Reading(val name: String, val encoder: Boolean, val nodes: Boolean, val relationships: Boolean):
  val sources = Seq(encoder, nodes, relationships).count(identity)

  case Encoder extends Reading("encoder", true, false, false)
  case Nodes extends Reading("nodes", false, true, false)
  case Decoders extends Reading("nodes+relationships", false, true, true)
  case EncoderNodes extends Reading("encoder+nodes", true, true, false)
  case Everything extends Reading("encoder+nodes+relationships", true, true, true)

object Reading:
  def named(name: String): Reading = values.find(_.name == name).getOrElse(sys.error(s"no reading named '$name': ${values.map(_.name).mkString(", ")}"))

/** What the decoder of a frozen model reads while it holds its states. */
enum Input(val name: String):

  /** The plan the model writes down itself, from the drawing alone. */
  case Transcribed extends Input("transcribed")

  /** The plan as it was drawn, in the order the model writes. */
  case TeacherForced extends Input("teacher-forced")

object Input:
  def named(name: String): Input = values.find(_.name == name).getOrElse(sys.error(s"no input named '$name': ${values.map(_.name).mkString(", ")}"))

/** A trained transcriber held still: what it writes down for a drawing, and the states it holds
  * while it reads the drawing and writes a plan down.
  */
trait Frozen:

  type Params
  given paramsTree: TensorTree[Params]
  val params: Params

  /** Plans as the decoder reads them. */
  type Records
  given recordsTree: TensorTree[Records]

  val name: String
  val checkpoint: Int
  val features: Int
  /** The side the model reads a drawing at, in pixels. */
  val canvas: Int

  def transcribed(images: Seq[Tensor3[Width, Height, Channel, Float32]]): Seq[FloorplanGraph]

  /** `plans` as the decoder reads them. Plans of a record are put in the order the model writes,
    * `ordered` deciding among nodes of a class; plans the model wrote are in that order already.
    */
  def laidOut(plans: Seq[FloorplanGraph], ordered: Option[Key]): Records

  /** The states `reading` takes of the plans `at`, and which of them each source holds. */
  def states(reading: Reading)(params: Params, images: Tensor4[Plan, Width, Height, Channel, Float32], records: Records, at: Tensor1[Plan, Int32]): (Tensor3[Plan, Context, Feature, Float32], Tensor3[Plan, Source, Context, Bool])

object Frozen:

  /** The newest checkpoint of the run a setup names, read as `model` reads it. */
  def apply(model: String, corpus: syntheticFloorplansDataset.FloorplanCorpus, size: String, order: String, relationshipOrder: String): Frozen = model match
    case "d2g" =>
      FrozenD2G(D2GSetup(corpus, d2s.config.D2SModelConfiguration.named(size)).copy(
        nodeOrder = d2s.floorplan.NodeOrder.named(order),
        relationshipOrder = d2g.floorplan.RelationshipOrder.named(relationshipOrder)
      ))
    case "d2g-pointer" | "d2g-pointer-prediction" =>
      val setup = D2GPointerSetup(corpus, d2s.config.D2SModelConfiguration.named(size)).copy(
        nodeOrder = d2s.floorplan.NodeOrder.named(order),
        relationshipOrder = d2gpointer.floorplan.RelationshipOrder.named(relationshipOrder)
      )
      FrozenD2GPointer(setup, predicting = model == "d2g-pointer-prediction")
    case "d2tok-graph" =>
      FrozenD2TokGraph(D2TokGraphSetup(corpus, d2tok.config.D2TokModelConfiguration.named(size)).copy(
        nodeOrder = d2tok.floorplan.SequenceOrder.named(order),
        relationshipOrder = d2tok.floorplangraph.RelationshipOrder.named(relationshipOrder)
      ))
    case "d2tok-twin" =>
      FrozenD2TokTwin(d2tok.floorplantwin.Twin.setup(corpus, d2tok.config.D2TokModelConfiguration.named(size)).copy(
        nodeOrder = d2tok.floorplan.SequenceOrder.named(order),
        relationshipOrder = d2tok.floorplangraph.RelationshipOrder.named(relationshipOrder)
      ))
    case _ => sys.error(s"no frozen model named '$model': d2g, d2g-pointer, d2g-pointer-prediction, d2tok-graph, d2tok-twin")

/** How many plans a model transcribes in one traced computation. */
private val TranscribedTogether = 32

private def newestOf(root: String) =
  val checkpoints = TensorTreeCheckpointer.latestIn(root).getOrElse(sys.error(s"no training run in $root"))
  println(s"reading ${checkpoints.rootPath}")
  checkpoints

/** The records of the plans `at`. */
private def rowsOf[N: Label, E: Label](records: FloorplanRecordBatch[Plan, N, E], at: Tensor1[Plan, Int32]): FloorplanRecordBatch[Plan, N, E] =
  val plans = Axis[Plan].at(at)
  FloorplanRecordBatch(
    records.nodeClass.slice(plans), records.startX.slice(plans), records.startY.slice(plans), records.endX.slice(plans), records.endY.slice(plans),
    records.relationship.slice(plans), records.subject.slice(plans), records.obj.slice(plans)
  )

/** The states `reading` takes from the encoded `patches`, the steps of the node decoder and those of
  * the relationship decoder, one source after the other along one context, and which of them each
  * source holds: every patch, and the steps that are `held`.
  */
private def inContext[P: Label, N: Label, R: Label, E: Label](reading: Reading)(
    patches: Tensor2[P, E, Float32],
    nodeSteps: Tensor2[N, E, Float32],
    nodesHeld: Tensor1[N, Bool],
    relationshipSteps: Tensor2[R, E, Float32],
    relationshipsHeld: Tensor1[R, Bool]
): (Tensor2[Context, Feature, Float32], Tensor2[Source, Context, Bool]) =
  val everyPatch = Tensor1(Axis[Context]).fromRange(0 until patches.shape(Axis[P])) >=! 0
  val read = Seq(
    (reading.encoder, patches.relabelAll((Axis[Context], Axis[Feature])), everyPatch),
    (reading.nodes, nodeSteps.relabelAll((Axis[Context], Axis[Feature])), nodesHeld.relabelTo(Axis[Context])),
    (reading.relationships, relationshipSteps.relabelAll((Axis[Context], Axis[Feature])), relationshipsHeld.relabelTo(Axis[Context]))
  ).collect { case (true, states, held) => (states, held) }
  val holds = read.indices.map: source =>
    read.zipWithIndex
      .map { case ((_, held), part) => if part == source then held else Tensor.like(held).fill(false) }
      .reduce(concatenate(_, _, Axis[Context]))
  (read.map(_._1).reduce(concatenate(_, _, Axis[Context])), stack(holds, Axis[Source]))

/** d2g: the patches of its document encoder, and the nodes and the relationships as its two decoders
  * carry them.
  */
class FrozenD2G(setup: D2GSetup) extends Frozen:

  type Params = D2G.Params[Float32]
  given paramsTree: TensorTree[Params] = D2G.Params.tensorTree
  type Records = FloorplanRecordBatch[Plan, d2s.Node, d2g.Edge]
  given recordsTree: TensorTree[Records] = TensorTree.derived

  private val checkpoints = newestOf(setup.checkpointRoot)
  val params = checkpoints.loadLatest[d2g.floorplan.train.SavedParams].getOrElse(sys.error(s"no checkpoint in ${checkpoints.rootPath}")).params
  private val (nodes, edges) = (Axis[d2s.Node] -> setup.nodeSlots, Axis[d2g.Edge] -> setup.edgeSlots)
  private val transcriber = d2g.floorplan.eval.Transcriber(nodes, edges, TranscribedTogether)

  val name = "d2g"
  val checkpoint = checkpoints.iterations.last
  val features = setup.embedding
  val canvas = setup.canvas

  def transcribed(images: Seq[Tensor3[Width, Height, Channel, Float32]]): Seq[FloorplanGraph] =
    images.grouped(TranscribedTogether).flatMap(transcriber(params, _)).toSeq

  def laidOut(plans: Seq[FloorplanGraph], ordered: Option[Key]): Records =
    val records = FloorplanRecordBatch.of(plans, Axis[Plan], nodes, edges)
    ordered.fold(records)(records.permuted(_, nodes, edges, setup.nodeOrder.classRank, setup.relationshipOrder.kindRank))

  def states(reading: Reading)(params: Params, images: Tensor4[Plan, Width, Height, Channel, Float32], records: Records, at: Tensor1[Plan, Int32]): (Tensor3[Plan, Context, Feature, Float32], Tensor3[Plan, Source, Context, Bool]) =
    val model = D2G(params)
    val anyQuery = Tensor1(Axis[PoolQuery], VType[Int32]).fromArray(Array(0))
    val asked = rowsOf(records, at)
    zipvmap(Axis[Plan])(images.slice(Axis[Plan].at(at)), asked.nodeClass, asked.startX, asked.startY, asked.endX, asked.endY, asked.relationship, asked.subject, asked.obj):
      case (image, nodeClass, startX, startY, endX, endY, relationship, subject, obj) =>
        val patches = model.encodeDocument(image)
        val record = FloorplanRecord(FloorplanNodes(nodeClass, startX, startY, endX, endY), FloorplanEdges(relationship, subject, obj))
        val (carriedNodes, _, carriedEdges, _) = model.decoded(patches, record, anyQuery, anyQuery)
        val nodesWritten = !(nodeClass elementEquals_! FloorplanClass.NoNode.id)
        val edgesWritten = !(relationship elementEquals_! FloorplanRelationship.NoRelationship.id)
        inContext(reading)(patches, carriedNodes, nodesWritten, carriedEdges, edgesWritten)

/** d2g-pointer: the patches of its document encoder, and the steps of its two decoders: the nodes and the
  * relationships as they carry them, or, `predicting`, a query of the pool at every slot up to the
  * end, before it answers the node or the relationship there.
  */
class FrozenD2GPointer(setup: D2GPointerSetup, predicting: Boolean) extends Frozen:

  type Params = D2GPointer.Params[Float32]
  given paramsTree: TensorTree[Params] = D2GPointer.Params.tensorTree
  type Records = FloorplanRecordBatch[Plan, d2s.Node, d2gpointer.Edge]
  given recordsTree: TensorTree[Records] = TensorTree.derived

  private val checkpoints = newestOf(setup.checkpointRoot)
  val params = checkpoints.loadLatest[d2gpointer.floorplan.train.SavedParams].getOrElse(sys.error(s"no checkpoint in ${checkpoints.rootPath}")).params
  private val (nodes, edges) = (Axis[d2s.Node] -> setup.nodeSlots, Axis[d2gpointer.Edge] -> setup.edgeSlots)
  private val transcriber = d2gpointer.floorplan.eval.Transcriber(nodes, edges, TranscribedTogether)

  val name = if predicting then "d2g-pointer-prediction" else "d2g-pointer"
  val checkpoint = checkpoints.iterations.last
  val features = setup.embedding
  val canvas = setup.canvas

  def transcribed(images: Seq[Tensor3[Width, Height, Channel, Float32]]): Seq[FloorplanGraph] =
    images.grouped(TranscribedTogether).flatMap(transcriber(params, _)).toSeq

  def laidOut(plans: Seq[FloorplanGraph], ordered: Option[Key]): Records =
    val records = FloorplanRecordBatch.of(plans, Axis[Plan], nodes, edges)
    ordered.fold(records)(records.permuted(_, nodes, edges, setup.nodeOrder.classRank, setup.relationshipOrder.kindRank))

  def states(reading: Reading)(params: Params, images: Tensor4[Plan, Width, Height, Channel, Float32], records: Records, at: Tensor1[Plan, Int32]): (Tensor3[Plan, Context, Feature, Float32], Tensor3[Plan, Source, Context, Bool]) =
    val model = D2GPointer(params)
    val anyQuery = Tensor1(Axis[PoolQuery], VType[Int32]).fromArray(Array(0))
    val (nodeSlots, edgeSlots) = (Tensor1(nodes.axis).fromRange(0 until nodes.size), Tensor1(edges.axis).fromRange(0 until edges.size))
    val asked = rowsOf(records, at)
    zipvmap(Axis[Plan])(images.slice(Axis[Plan].at(at)), asked.nodeClass, asked.startX, asked.startY, asked.endX, asked.endY, asked.relationship, asked.subject, asked.obj):
      case (image, nodeClass, startX, startY, endX, endY, relationship, subject, obj) =>
        val patches = model.encodeDocument(image)
        val record = FloorplanRecord(FloorplanNodes(nodeClass, startX, startY, endX, endY), FloorplanEdges(relationship, subject, obj))
        val (carriedNodes, answeringNodes, carriedEdges, answeringEdges) = model.decoded(patches, record, anyQuery, anyQuery)
        val nodesWritten = !(nodeClass elementEquals_! FloorplanClass.NoNode.id)
        val edgesWritten = !(relationship elementEquals_! FloorplanRelationship.NoRelationship.id)
        if predicting then
          val (nodesAnswered, edgesAnswered) = (nodeSlots <=! nodesWritten.asInt(VType[Int32]).sum, edgeSlots <=! edgesWritten.asInt(VType[Int32]).sum)
          inContext(reading)(patches, answeringNodes.squeeze(Axis[PoolQuery]), nodesAnswered, answeringEdges.squeeze(Axis[PoolQuery]), edgesAnswered)
        else inContext(reading)(patches, carriedNodes, nodesWritten, carriedEdges, edgesWritten)

/** d2tok-graph: the patches of its document encoder, and its decoder's state at every word it
  * reads: those of the nodes, from the start up to the last word of the last node, and those of the
  * relationships after them, up to the word before the end.
  */
class FrozenD2TokGraph(setup: D2TokGraphSetup) extends Frozen:

  type Params = D2Tok.Params[Float32]
  given paramsTree: TensorTree[Params] = D2Tok.Params.tensorTree
  type Records = FloorplanRecordBatch[Plan, d2tok.Node, d2tok.Relationship]
  given recordsTree: TensorTree[Records] = TensorTree.derived

  private val checkpoints = newestOf(setup.checkpointRoot)
  val params = checkpoints.loadLatest[D2TokTrainState].getOrElse(sys.error(s"no checkpoint in ${checkpoints.rootPath}")).params
  private val (nodes, relationships) = (Axis[d2tok.Node] -> setup.corpus.maxNodes, Axis[d2tok.Relationship] -> setup.corpus.maxRelationships)
  private val tokens = Axis[d2tok.Token] -> setup.tokens
  private val transcriber = GraphTranscriber(setup, TranscribedTogether)

  val name = "d2tok-graph"
  val checkpoint = checkpoints.iterations.last
  val features = setup.embedding
  val canvas = setup.canvas

  def transcribed(images: Seq[Tensor3[Width, Height, Channel, Float32]]): Seq[FloorplanGraph] =
    images.grouped(TranscribedTogether).flatMap(transcriber(params, _)).toSeq

  def laidOut(plans: Seq[FloorplanGraph], ordered: Option[Key]): Records =
    val records = FloorplanRecordBatch.of(plans, Axis[Plan], nodes, relationships)
    ordered.fold(records)(records.permuted(_, nodes, relationships, setup.nodeClassRank, setup.relationshipOrder.kindRank))

  def states(reading: Reading)(params: Params, images: Tensor4[Plan, Width, Height, Channel, Float32], records: Records, at: Tensor1[Plan, Int32]): (Tensor3[Plan, Context, Feature, Float32], Tensor3[Plan, Source, Context, Bool]) =
    val model = D2Tok(params)
    val positions = Tensor1(tokens.axis).fromRange(0 until tokens.size)
    val asked = rowsOf(records, at)
    zipvmap(Axis[Plan])(images.slice(Axis[Plan].at(at)), asked.nodeClass, asked.startX, asked.startY, asked.endX, asked.endY, asked.relationship, asked.subject, asked.obj):
      case (image, nodeClass, startX, startY, endX, endY, relationship, subject, obj) =>
        val record = FloorplanRecord(FloorplanNodes(nodeClass, startX, startY, endX, endY), FloorplanEdges(relationship, subject, obj))
        val (written, count) = setup.words.written(record, tokens)
        val read = concatenate(Tensor0(setup.words.start).prependAxis(tokens.axis), written.slice(tokens.axis.at(0 until tokens.size - 1)), tokens.axis)
        val patches = model.encodeDocument(image)
        val carried = model.carried(patches, read)
        val nodeWords = (!(nodeClass elementEquals_! FloorplanClass.NoNode.id)).asInt(VType[Int32]).sum * setup.words.perNode
        val ofNodes = positions <=! nodeWords
        inContext(reading)(patches, carried, ofNodes, carried, !ofNodes and (positions <=! (count - 1)))

/** d2tok-twin: the patches of its document encoder, its node decoder's state at every word of the
  * nodes, as for d2tok-graph, and its relationship decoder's state at every word of the
  * relationships, up to the word before the end.
  */
class FrozenD2TokTwin(setup: D2TokGraphSetup) extends Frozen:

  type Params = D2TokTwin.Params[Float32]
  given paramsTree: TensorTree[Params] = D2TokTwin.Params.tensorTree
  type Records = FloorplanRecordBatch[Plan, d2tok.Node, d2tok.Relationship]
  given recordsTree: TensorTree[Records] = TensorTree.derived

  private val checkpoints = newestOf(setup.checkpointRoot)
  val params = checkpoints.loadLatest[D2TokTwinTrainState].getOrElse(sys.error(s"no checkpoint in ${checkpoints.rootPath}")).params
  private val (nodes, relationships) = (Axis[d2tok.Node] -> setup.corpus.maxNodes, Axis[d2tok.Relationship] -> setup.corpus.maxRelationships)
  private val (nodeTokens, relationshipTokens) = (Axis[d2tok.Token] -> Twin.nodeTokens(setup), Axis[d2tok.Token] -> Twin.relationshipTokens(setup))
  private val transcriber = TwinTranscriber(setup, TranscribedTogether)

  val name = Twin.Model
  val checkpoint = checkpoints.iterations.last
  val features = setup.embedding
  val canvas = setup.canvas

  def transcribed(images: Seq[Tensor3[Width, Height, Channel, Float32]]): Seq[FloorplanGraph] =
    images.grouped(TranscribedTogether).flatMap(transcriber(params, _)).toSeq

  def laidOut(plans: Seq[FloorplanGraph], ordered: Option[Key]): Records =
    val records = FloorplanRecordBatch.of(plans, Axis[Plan], nodes, relationships)
    ordered.fold(records)(records.permuted(_, nodes, relationships, setup.nodeClassRank, setup.relationshipOrder.kindRank))

  def states(reading: Reading)(params: Params, images: Tensor4[Plan, Width, Height, Channel, Float32], records: Records, at: Tensor1[Plan, Int32]): (Tensor3[Plan, Context, Feature, Float32], Tensor3[Plan, Source, Context, Bool]) =
    val model = D2TokTwin(params)
    val (nodePositions, relationshipPositions) = (Tensor1(nodeTokens.axis).fromRange(0 until nodeTokens.size), Tensor1(relationshipTokens.axis).fromRange(0 until relationshipTokens.size))
    def readFor(written: Tensor1[d2tok.Token, Int32]) =
      concatenate(Tensor0(setup.words.start).prependAxis(Axis[d2tok.Token]), written.slice(Axis[d2tok.Token].at(0 until written.shape(Axis[d2tok.Token]) - 1)), Axis[d2tok.Token])
    val asked = rowsOf(records, at)
    zipvmap(Axis[Plan])(images.slice(Axis[Plan].at(at)), asked.nodeClass, asked.startX, asked.startY, asked.endX, asked.endY, asked.relationship, asked.subject, asked.obj):
      case (image, nodeClass, startX, startY, endX, endY, relationship, subject, obj) =>
        val (nodeWords, nodeCount) = setup.words.nodesWritten(FloorplanNodes(nodeClass, startX, startY, endX, endY), nodeTokens)
        val (relationshipWords, relationshipCount) = setup.words.relationshipsWritten(FloorplanEdges(relationship, subject, obj), relationshipTokens)
        val patches = model.nodes.encodeDocument(image)
        val carried = model.nodes.carried(patches, readFor(nodeWords))
        val related = model.related(patches, carried, nodeCount, readFor(relationshipWords))
        inContext(reading)(patches, carried, nodePositions <=! (nodeCount - 1), related, relationshipPositions <=! (relationshipCount - 1))
