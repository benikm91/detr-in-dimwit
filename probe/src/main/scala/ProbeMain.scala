import syntheticFloorplansDataset.FloorplanCorpus

/** Probes the newest checkpoint of a d2g, d2g-pointer, d2tok-graph or d2tok-twin run, read from
  * `CHECKPOINT_DIR` as its scoring reads it, for every [[probe.Task]]:
  * `sbt "probe/runMain probeTasks d2tok-graph synthetic-floorplans-furnished s-deep walls-first by-kind nodes transcribed 1000 1 0"`.
  *
  * @param model d2g, d2g-pointer, d2tok-graph or d2tok-twin; or d2g-pointer-prediction, a d2g-pointer
  *              run read at the query rows of its decoders.
  * @param order The node order the run was trained in, and `relationshipOrder` its relationship order.
  * @param reading encoder, nodes, nodes+relationships, encoder+nodes or encoder+nodes+relationships.
  * @param input transcribed, the plan the model writes from the drawing; or teacher-forced, the plan
  *              as it was drawn.
  * @param plans How many plans of the training split the probe learns from.
  * @param depth How many times the probe's query attends to the states.
  */
@main
def probeTasks(model: String, corpus: String, size: String, order: String, relationshipOrder: String, reading: String, input: String, plans: Int, depth: Int, seed: Int): Unit =
  dimwit.initialize()
  val plansOf = FloorplanCorpus.named(corpus)
  probe.probeTranscriber(
    probe.Frozen(model, plansOf, size, order, relationshipOrder),
    plansOf,
    size,
    probe.Reading.named(reading),
    probe.Input.named(input),
    plans,
    depth,
    seed
  )
