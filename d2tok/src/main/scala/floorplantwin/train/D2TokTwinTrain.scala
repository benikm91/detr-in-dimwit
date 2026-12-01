package d2tok.floorplantwin.train

import d2tok.*
import d2tok.floorplangraph.config.*
import d2tok.floorplantwin.Twin
import d2tok.model.*
import dataset.DrawingDataset.Split
import dataset.History
import dataset.Runs
import dataset.drawingsOf
import deepwit.checkpointing.TensorTreeCheckpointer
import deepwit.optimizer.ConstantLearningRate
import deepwit.optimizer.CosineDecay
import deepwit.optimizer.LearningRateSchedule
import deepwit.optimizer.LearningRateScheduler
import deepwit.optimizer.LearningRateSchedulerState
import deepwit.optimizer.LinearWarmup
import deepwit.optimizer.clipGlobalNorm
import deepwit.training.Monitor
import deepwit.training.tapEvery
import dimwit.*
import dimwit.TreeOf.ops.++
import dimwit.TreeOf.ops.**!
import dimwit.jax.Jax
import dimwit.optimizer.Adam
import dimwit.optimizer.AdamState
import dimwit.optimizer.AdamW
import dimwit.sharding.*
import dimwit.tensor.Tensor4
import syntheticFloorplansDataset.FloorplanEdges
import syntheticFloorplansDataset.FloorplanNodes
import syntheticFloorplansDataset.FloorplanRecordBatch
import syntheticFloorplansDataset.SyntheticFloorplans

import scala.language.implicitConversions

case class D2TokTwinTrainState(
    params: D2TokTwin.Params[Float32],
    optimizerState: LearningRateSchedulerState[D2TokTwin.Params[Float32], AdamState],
    linearization: Key,
    loss: Tensor0[Float32]
)

/** Trains a [[D2TokTwin]] from nothing, in Float32: every word of a record predicted from the
  * document and the words before it — a relationship word from the node words too. As d2g adds its
  * node and its edge loss, each sequence is averaged over its own words and the two are added.
  *
  * A step's batch is read in `slices` that are sent through the model one after another, and the
  * step is taken on the gradients summed over them.
  */
def trainTwinTranscriber(setup: D2TokGraphSetup, slices: Int): Unit =
  println(s"training ${Twin.Model} in $slices slices a step, $setup")

  dimwit.initialize()
  trait Batch derives Label
  trait Slice derives Label // One of the parts a step's batch goes through the model in, one after another
  trait X derives MeshLabel
  val mesh = Mesh1(MeshAxis[X] -> Jax.devices.size)
  val batchSize = setup.batchSize
  val sliceSize = batchSize / slices
  require(batchSize % slices == 0 && sliceSize % mesh.sizeOf(MeshAxis[X]) == 0, s"a batch of $batchSize does not cut into $slices slices that split over $mesh")
  val numTotalSteps = setup.numSamples / batchSize
  val warmupSteps = setup.warmupSamples / batchSize
  val cooldownSteps = setup.cooldownSamples / batchSize
  val checkpointEvery = setup.checkpointEverySamples / batchSize
  require(numTotalSteps % checkpointEvery == 0, s"$numTotalSteps steps do not end on a checkpoint, which is where the cooldown ends")
  println(s"$mesh on ${Jax.devices.head.platform}, $batchSize drawings per step in slices of $sliceSize, $numTotalSteps steps")

  val (nodeTokens, relationshipTokens) = (Axis[Token] -> Twin.nodeTokens(setup), Axis[Token] -> Twin.relationshipTokens(setup))
  println(s"nodes written in ${nodeTokens.size} words, relationships in ${relationshipTokens.size}")
  val (nodes, relationships) = (Axis[Node] -> setup.corpus.maxNodes, Axis[Relationship] -> setup.corpus.maxRelationships)
  val data = SyntheticFloorplans.open(Axis[Width], Axis[Height], Axis[Channel], Axis[Node], Axis[Relationship])(setup.corpus, Split.Train, setup.canvas)

  val (initKey, dataKey) = Random.Key(setup.seed).splitToTuple(2)

  val schedule: LearningRateSchedule =
    LinearWarmup(setup.learningRate, warmupSteps)
      .followBy(ConstantLearningRate(setup.learningRate, numTotalSteps - warmupSteps - cooldownSteps))
      .followBy(CosineDecay(setup.learningRate, setup.finalLearningRate, cooldownSteps))
  val optimizer = LearningRateScheduler(lr => AdamW(Adam(learningRate = lr, beta2 = setup.adamBeta2), setup.weightDecay), schedule)

  val initialParams = D2TokTwin.Params.init(
    numLayers = setup.numLayers,
    numHeads = setup.numHeads,
    embedding = setup.embedding,
    words = setup.words.size,
    nodeTokens = nodeTokens.size,
    relationshipTokens = relationshipTokens.size,
    key = initKey
  )

  trait Parameter derives Label
  val (flattenParams, _) = TensorTree.ravel(initialParams, Axis[Parameter])
  println(s"parameters: ${flattenParams(initialParams).shape(Axis[Parameter])}")

  /** The words of a sequence after the start, as the decoder reads them to predict `written`. */
  def readFor(written: Tensor1[Token, Int32]) =
    concatenate(Tensor0(setup.words.start).prependAxis(Axis[Token]), written.slice(Axis[Token].at(0 until written.shape(Axis[Token]) - 1)), Axis[Token])

  /** The cross entropy of the first `count` words `written`, summed. */
  def missed(scored: Tensor2[Token, Word, Float32], written: Tensor1[Token, Int32], count: Tensor0[Int32]) =
    val positions = Tensor1(Axis[Token]).fromRange(0 until written.shape(Axis[Token]))
    val perWord = zipvmap(Axis[Token])(scored, written)((scores, word) => -scores.logSoftmax(Axis[Word]).slice(Axis[Word].at(word)))
    (perWord * (positions <=! (count - 1)).asFloat(VType[Float32])).sum

  /** The mean loss over the plans of a slice, whatever axis `S` they lie along: the cross entropy of
    * the node words and of the relationship words, each averaged over its own words, their ends
    * among them.
    */
  def cost[S: Label](
      images: Tensor4[S, Width, Height, Channel, Float32],
      records: FloorplanRecordBatch[S, Node, Relationship]
  )(params: D2TokTwin.Params[Float32]): Tensor0[Float32] =
    val model = D2TokTwin(params)
    zipvmap(Axis[S])(images, records.nodeClass, records.startX, records.startY, records.endX, records.endY, records.relationship, records.subject, records.obj):
      case (image, nodeClass, startX, startY, endX, endY, relationship, subject, obj) =>
        val (nodeWords, nodeCount) = setup.words.nodesWritten(FloorplanNodes(nodeClass, startX, startY, endX, endY), nodeTokens)
        val (relationshipWords, relationshipCount) = setup.words.relationshipsWritten(FloorplanEdges(relationship, subject, obj), relationshipTokens)
        val (nodeScores, relationshipScores) = model.logits(image, readFor(nodeWords), nodeCount, readFor(relationshipWords))
        missed(nodeScores, nodeWords, nodeCount) / nodeCount.asFloat(VType[Float32]) +
          missed(relationshipScores, relationshipWords, relationshipCount) / relationshipCount.asFloat(VType[Float32])
    .mean

  /** A step's drawings and the fields of their records, stacked along `Slice`, every device holding
    * its share of each slice.
    */
  type Sliced = (
      Tensor4[Slice, Batch |@| X, Height, Width, UInt8],
      Tensor3[Slice, Batch |@| X, Node, Int32],
      Tensor3[Slice, Batch |@| X, Node, Float32],
      Tensor3[Slice, Batch |@| X, Node, Float32],
      Tensor3[Slice, Batch |@| X, Node, Float32],
      Tensor3[Slice, Batch |@| X, Node, Float32],
      Tensor3[Slice, Batch |@| X, Relationship, Int32],
      Tensor3[Slice, Batch |@| X, Relationship, Int32],
      Tensor3[Slice, Batch |@| X, Relationship, Int32]
  )

  /** The step taken on the gradients of the whole batch, its slices sent through the model one
    * after another on the devices.
    */
  def step(sliced: Sliced, state: D2TokTwinTrainState): D2TokTwinTrainState =
    val (nextLinearization, forThisStep) = state.linearization.splitToTuple(2)
    val ((_, gradients), costs) = scan(Axis[Slice])((forThisStep, state.params **! Tensor0(0f)), sliced):
      case ((linearization, summed), (pixels, nodeClass, startX, startY, endX, endY, relationship, subject, obj)) =>
        val (nextSlice, thisSlice) = linearization.splitToTuple(2)
        val laidOut = FloorplanRecordBatch(nodeClass, startX, startY, endX, endY, relationship, subject, obj)
          .permuted(thisSlice, nodes, relationships, setup.nodeClassRank, setup.relationshipOrder.kindRank)
        val (sliceCost, sliceGradients) = Autodiff.valueAndGrad(cost(drawingsOf(pixels, Axis[Channel]), laidOut))(state.params)
        ((nextSlice, summed ++ sliceGradients.value), sliceCost)
    val (params, optimizerState) = optimizer.update(Grad(gradients **! Tensor0(1f / slices)).clipGlobalNorm(setup.maxGradientNorm), state.params, state.optimizerState)
    D2TokTwinTrainState(params, optimizerState, nextLinearization, state.loss * 0.99f + costs.mean * 0.01f)
  val jitStep = jitDonatingUnsafe(step)

  /** A step's slices, stacked along `Slice` and sent from the host, every device holding its share of each. */
  def shard(batch: Seq[dataset.Batch[Batch, Width, Height, FloorplanRecordBatch[Batch, Node, Relationship]]]): Sliced =
    val over = Axis[Batch] -> MeshAxis[X]
    def stacked[T <: Tuple: Labels, V](field: dataset.Batch[Batch, Width, Height, FloorplanRecordBatch[Batch, Node, Relationship]] => Tensor[T, V]) =
      stack(batch.map(field), Axis[Slice])
    (
      stacked(_.pixels).shard(mesh, over),
      stacked(_.target.nodeClass).shard(mesh, over),
      stacked(_.target.startX).shard(mesh, over),
      stacked(_.target.startY).shard(mesh, over),
      stacked(_.target.endX).shard(mesh, over),
      stacked(_.target.endY).shard(mesh, over),
      stacked(_.target.relationship).shard(mesh, over),
      stacked(_.target.subject).shard(mesh, over),
      stacked(_.target.obj).shard(mesh, over)
    )

  /** The run's own folder, continued where it already holds checkpoints. */
  val checkpointer = TensorTreeCheckpointer.latestIn(setup.checkpointRoot) match
    case Some(started) => TensorTreeCheckpointer(started.rootPath, overwrite = true)
    case None          => TensorTreeCheckpointer.newIn(setup.checkpointRoot)
  val taken = checkpointer.iterations.maxOption.getOrElse(0)
  val initialState = if taken == 0 then D2TokTwinTrainState(initialParams, optimizer.init(initialParams), dataKey, 0f)
    else checkpointer.load[D2TokTwinTrainState](taken).getOrElse(sys.error(s"checkpoint $taken of ${checkpointer.rootPath} will not load"))
  if taken > 0 then println(s"continuing ${checkpointer.rootPath} from step $taken")
  val history = History(checkpointer.rootPath)
  val monitor = Monitor.ConcatMonitor[D2TokTwinTrainState](List(
    Monitor.StepMonitor(),
    Monitor.LossMonitor(_.loss.item),
    Monitor.LearningRateMonitor(schedule),
    Monitor.PerformanceMonitor(batchSize)
  ))

  val started = System.nanoTime
  data.batches(Axis[Batch] -> sliceSize, afterSteps = taken * slices)
    .grouped(slices)
    .scanLeft(initialState)((state, batch) => jitStep(shard(batch), state))
    .tapEvery(100):
      case (state, step) => println(monitor.report(taken + step, state))
    .tapEvery(checkpointEvery):
      case (state, step) =>
        checkpointer.save(state, taken + step)
        history.add(taken + step, state.loss.item)
        println(s"Step ${taken + step} | checkpoint saved to ${checkpointer.rootPath}")
    .drop(numTotalSteps - taken)
    .next()
  Runs.noteTrainingSeconds(checkpointer.rootPath, (System.nanoTime - started) / 1_000_000_000)
