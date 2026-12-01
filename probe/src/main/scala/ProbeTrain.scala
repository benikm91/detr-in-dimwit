package probe

import dataset.DrawingDataset.Split
import dataset.Runs
import deepwit.optimizer.CosineDecay
import deepwit.optimizer.LearningRateScheduler
import deepwit.optimizer.LinearWarmup
import dimwit.*
import dimwit.optimizer.Adam
import dimwit.optimizer.AdamW
import documentEncoder.Channel
import documentEncoder.Height
import documentEncoder.Width
import syntheticFloorplansDataset.FloorplanCorpus
import syntheticFloorplansDataset.FloorplanGraph
import syntheticFloorplansDataset.SyntheticFloorplans

import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardOpenOption
import scala.language.implicitConversions

/** Probes a frozen transcriber: for every [[Task]], trains an [[AttentiveProbe]] on the states the
  * model holds for the first `plans` plans of the training split, and scores it on the whole test
  * split. Each task's accuracy is appended to one CSV, beside how often the test split's commonest
  * answer is right, which is what a probe that learned nothing scores.
  *
  * @param depth How many times the probe's query attends to the states.
  */
def probeTranscriber(frozen: Frozen, corpus: FloorplanCorpus, size: String, reading: Reading, input: Input, plans: Int, depth: Int, seed: Int): Unit =
  println(s"probing ${frozen.name} at step ${frozen.checkpoint}: its ${reading.name} states, reading ${input.name} plans, on $plans training plans, depth $depth, seed $seed")
  import frozen.given

  trait Node derives Label
  trait Edge derives Label
  val (probeKey, orderKey) = Random.Key(seed).splitToTuple(2)

  /** The first `count` plans of a split: the drawings on the devices, the records they were drawn
    * from, and the records as the decoder reads them.
    */
  def firstPlans(split: Split, count: Int) =
    val samples = SyntheticFloorplans.open(Axis[Width], Axis[Height], Axis[Channel], Axis[Node], Axis[Edge])(corpus, split, frozen.canvas).samples.take(count).toSeq
    val drawn = samples.map(sample => FloorplanGraph.of(sample.target))
    val decoderReads = input match
      case Input.Transcribed   => frozen.laidOut(frozen.transcribed(samples.map(_.image)), None)
      case Input.TeacherForced => frozen.laidOut(drawn, Some(orderKey))
    (stack(samples.map(_.image), Axis[Plan]), drawn, decoderReads)

  val (trainImages, trainDrawn, trainReads) = firstPlans(Split.Train, plans)
  val (testImages, testDrawn, testReads) = firstPlans(Split.Test, Int.MaxValue)
  println(s"${trainDrawn.size} plans to train on, ${testDrawn.size} to test on")

  val schedule = LinearWarmup(LearningRate, ProbeSteps / 10).followBy(CosineDecay(LearningRate, 0f, ProbeSteps - ProbeSteps / 10))
  val optimizer = LearningRateScheduler(lr => AdamW(Adam(learningRate = lr), WeightDecay), schedule)

  def indices(at: Seq[Int]) = Tensor1(Axis[Plan], VType[Int32]).fromArray(at.toArray)

  def scores(probeParams: AttentiveProbe.Params[Float32], frozenParams: frozen.Params, split: (Tensor4[Plan, Width, Height, Channel, Float32], frozen.Records), at: Tensor1[Plan, Int32]): Tensor2[Plan, Answer, Float32] =
    val (images, records) = split
    val (states, holds) = frozen.states(reading)(frozenParams, images, records, at)
    val probe = AttentiveProbe(probeParams)
    zipvmap(Axis[Plan])(states, holds)(probe(_, _))

  def gradientStep(frozenParams: frozen.Params, split: (Tensor4[Plan, Width, Height, Channel, Float32], frozen.Records, Tensor1[Plan, Int32]), at: Tensor1[Plan, Int32], state: ProbeState): ProbeState =
    val (images, records, answers) = split
    val wanted = answers.slice(Axis[Plan].at(at))
    val (cost, gradients) = Autodiff.valueAndGrad: (probeParams: AttentiveProbe.Params[Float32]) =>
      val scored = scores(probeParams, frozenParams, (images, records), at)
      zipvmap(Axis[Plan])(scored, wanted)((answerScores, answer) => -answerScores.logSoftmax(Axis[Answer]).slice(Axis[Answer].at(answer))).mean
    .apply(state.params)
    val (params, optimizerState) = optimizer.update(gradients, state.params, state.optimizerState)
    ProbeState(params, optimizerState, cost)
  val jitGradientStep = jitDonatingUnsafe(gradientStep)
  val jitScores = jit(scores)

  val csv = Path.of(Runs.outputDir, s"probe-${frozen.name}-${corpus.name}-$size.csv")
  if !Files.exists(csv) then Files.writeString(csv, "model,corpus,size,step,reading,input,plans,depth,seed,task,accuracy,commonest\n")

  Task.values.foreach: task =>
    val initialParams = AttentiveProbe.Params.init(depth, ProbeHeads, frozen.features, reading.sources, task.answers, probeKey)
    val trainAnswers = Tensor1(Axis[Plan], VType[Int32]).fromArray(trainDrawn.map(task.answer).toArray)
    val trained = (0 until ProbeSteps).iterator
      .map(step => indices((step * BatchSize until (step + 1) * BatchSize).map(_ % trainDrawn.size)))
      .foldLeft(ProbeState(initialParams, optimizer.init(initialParams), 0f)): (state, at) =>
        jitGradientStep(frozen.params, (trainImages, trainReads, trainAnswers), at, state)

    val testAnswers = testDrawn.map(task.answer)
    val predicted = testAnswers.indices.grouped(BatchSize).flatMap: at =>
      jitScores(trained.params, frozen.params, (testImages, testReads), indices(at)).argmax(Axis[Answer]).toArray
    val accuracy = predicted.zip(testAnswers).count(_ == _).toFloat / testAnswers.size
    val commonest = testAnswers.groupBy(identity).values.map(_.size).max.toFloat / testAnswers.size
    println(f"${task.name}%-26s accuracy ${accuracy * 100}%.2f%%, commonest answer ${commonest * 100}%.2f%%, final loss ${trained.loss.item}%.4f")
    Files.writeString(csv, f"${frozen.name},${corpus.name},$size,${frozen.checkpoint},${reading.name},${input.name},${trainDrawn.size},$depth,$seed,${task.name},${accuracy * 100}%.2f,${commonest * 100}%.2f\n", StandardOpenOption.APPEND)
    // A task's thousands of steps leave as many Python objects behind, freed only once the JVM collects them.
    System.gc()
  println(s"written to $csv")

case class ProbeState(
    params: AttentiveProbe.Params[Float32],
    optimizerState: deepwit.optimizer.LearningRateSchedulerState[AttentiveProbe.Params[Float32], dimwit.optimizer.AdamState],
    loss: Tensor0[Float32]
)

private val ProbeSteps = 4000
private val BatchSize = 64
private val ProbeHeads = 8
private val LearningRate = 1e-3f
private val WeightDecay = 0.05f
