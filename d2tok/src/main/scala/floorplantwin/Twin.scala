package d2tok.floorplantwin

import d2tok.config.D2TokModelConfiguration
import d2tok.floorplangraph.config.D2TokGraphSetup
import dataset.Runs
import syntheticFloorplansDataset.FloorplanCorpus

/** A [[d2tok.model.D2TokTwin]] is set up as d2tok-graph is, to the last hyperparameter, and writes
  * the same words; only its checkpoints are its own.
  */
object Twin:

  def setup(corpus: FloorplanCorpus, size: D2TokModelConfiguration): D2TokGraphSetup =
    D2TokGraphSetup(corpus, size).copy(checkpointRoot = s"${Runs.checkpointDir}/d2tok-twin/${corpus.name}-${size.name}")

  /** How many words the most nodes of a setup's corpus are written in, their end among them. */
  def nodeTokens(setup: D2TokGraphSetup): Int = setup.words.tokens(setup.corpus.maxNodes, 0)

  /** How many words the most relationships of a setup's corpus are written in, their end among them. */
  def relationshipTokens(setup: D2TokGraphSetup): Int = setup.words.tokens(0, setup.corpus.maxRelationships)

  /** What the metrics, transcripts and probes are filed under. */
  val Model = "d2tok-twin"
