import d2s.config.D2SModelConfiguration
import dataset.DrawingDataset.Split
import syntheticFloorplansDataset.FloorplanCorpus

/** Entry points for the D2G experiments, on a corpus of synthetic floor plans (see
  * [[FloorplanCorpus]]) at a model configuration (e.g., `s`):
  * `sbt "d2g/runMain d2gTrain synthetic-floorplans s free free 0"`.
  *
  * The orders are the nodes' one of [[d2s.floorplan.NodeOrder.named]] and the relationships' one of
  * [[d2g.floorplan.RelationshipOrder.named]]. See [[D2SModelConfiguration]] for the sizes.
  *
  * [[d2gTrain]] trains a run in an order of the nodes and of the relationships, from a seed, so that a
  * setting can be run again.
  * [[d2gTrainFromScratch]] trains every part of a model, nodes and relationships together, from
  * nothing; [[d2gTrainFromScratchInSlices]] does so for a batch too big for the GPUs, a slice of it
  * at a time.
  * [[d2gFineTune]] trains every part of a run further, from one of its checkpoints.
  * [[d2gEval]] scores the newest run of that corpus and size (greedy decoding).
  * [[d2gTest]] scores its last checkpoint on the test split.
  * [[d2gPlot]] shows what a run transcribes (visualization).
  */

@main
def d2gTrain(corpus: String, size: String, order: String, relationshipOrder: String, seed: Int): Unit =
  d2g.floorplan.train.trainTranscriber(ordered(corpus, size, order, relationshipOrder, seed))

@main
def d2gTrainFromScratch(corpus: String, size: String, order: String, relationshipOrder: String, seed: Int): Unit =
  d2g.floorplan.train.trainWhole(ordered(corpus, size, order, relationshipOrder, seed), startingFrom = None)

@main
def d2gTrainFromScratchInSlices(corpus: String, size: String, order: String, relationshipOrder: String, seed: Int, slices: Int): Unit =
  d2g.floorplan.train.trainWholeInSlices(ordered(corpus, size, order, relationshipOrder, seed), slices)

/** As long as training from scratch, at a learning rate that leaves what the model already knows
  * largely in place.
  */
@main
def d2gFineTune(corpus: String, size: String, order: String, relationshipOrder: String, seed: Int, checkpoint: String): Unit =
  d2g.floorplan.train.trainWhole(ordered(corpus, size, order, relationshipOrder, seed).copy(learningRate = 1e-4f), startingFrom = Some(checkpoint))

@main
def d2gEval(corpus: String, size: String): Unit = d2g.floorplan.eval.scoreTranscriber(setup(corpus, size), size, Split.Validation)

@main
def d2gTest(corpus: String, size: String): Unit = d2g.floorplan.eval.scoreTranscriber(setup(corpus, size), size, Split.Test)

@main
def d2gPlot(corpus: String, size: String): Unit = d2g.floorplan.eval.plotTranscriber(setup(corpus, size))

private def ordered(corpus: String, size: String, order: String, relationshipOrder: String, seed: Int) =
  setup(corpus, size).copy(
    nodeOrder = d2s.floorplan.NodeOrder.named(order),
    relationshipOrder = d2g.floorplan.RelationshipOrder.named(relationshipOrder),
    seed = seed
  )

private def setup(corpus: String, size: String) = d2g.floorplan.config.D2GSetup(FloorplanCorpus.named(corpus), D2SModelConfiguration.named(size))
