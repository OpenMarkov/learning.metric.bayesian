package org.openmarkov.learning.metric.bayesian;


import java.util.ArrayList;
import java.util.HashMap;

import javax.swing.event.UndoableEditEvent;
import javax.swing.undo.UndoableEdit;

import org.openmarkov.core.action.AddLinkEdit;
import org.openmarkov.core.action.InvertLinkEdit;
import org.openmarkov.core.action.PNEdit;
import org.openmarkov.core.action.PNUndoableEditEvent;
import org.openmarkov.core.action.RemoveLinkEdit;
import org.openmarkov.core.learning.util.FrequencyCalculator;
import org.openmarkov.core.model.network.ProbNet;
import org.openmarkov.core.model.network.ProbNode;
import org.openmarkov.core.model.network.Variable;
import org.openmarkov.learning.algorithm.scoreAndSearch.metric.Metric;
import org.openmarkov.learning.algorithm.scoreAndSearch.metric.annotation.MetricType;
import org.openmarkov.learning.algorithm.scoreAndSearch.metric.util.MathUtils;

/** This class implements the Bayesian metric.
 * @author joliva
 * @author manuel
 * @author fjdiez
 * @author ibermejo
 * @version 1.0
 * @since OpenMarkov 1.0 */
@MetricType(name = "Bayesian")
public class BayesianMetric extends Metric {

    /** Current Score */
    protected double cachedScore;
    
    /** HashMap with the score of each node. (We do not want to
     * recalculate the score of all the nodes of the net every time
     * we make an edition)*/
    protected HashMap<String, Double> cachedNodeScores; 

    /** ProbNet the cached results refer to */
    protected ProbNet probNet;
    
    /** Case database the cached results refer to */
    protected int[][] cases;    
    
    /** Parameter alpha */
    protected double alpha = 0.5;
    
    
    //Constructor
    /**
     * After constructing the metric, we evaluate the given net.
     * @param probNet <code>ProbNet</code> to evaluate.
     * @param cases <code>double[][]</code> database cases.
     * @param alpha <code>double</code> alpha parameter.
     * @throws openmarkov.exceptions.NotEnoughMemoryException
     */
    public BayesianMetric(double alpha) 
    {
        cachedNodeScores = new HashMap<String, Double>();
        this.alpha = alpha;
        cachedScore = Double.NEGATIVE_INFINITY;
    }
    
    private void init(ProbNet probNet, int[][] cases)
    {
        cachedNodeScores = new HashMap<String, Double>();
        // Register to the new ProbNet
        if(this.probNet != null)
        {
            this.probNet.getPNESupport ().removeUndoableEditListener (this);
        }
        probNet.getPNESupport ().addUndoableEditListener (this);
        this.probNet = probNet;
        this.cases = cases;
    }
    
    /**
     * Scores the associated network. 
     * @param probNet <code>ProbNet</code> to score
     * @param cases case database
     * @return <code>double</code> score of the net 
     * @throws openmarkov.exceptions.NotEnoughMemoryException
     */
    @Override
    public double score(ProbNet probNet, int[][] cases) {

        if(probNet != this.probNet || cases != this.cases)
        {
            init(probNet, cases);
            updateCache(probNet, cases);
        }
        return cachedScore;
    }
    
    @Override
    /**
     * Scores the associated network with the given edition. In fact, this
     * method call another method depending the type of edition it receives.
     * @param probNet <code>ProbNet</code> to score
     * @param cases case database
     * @param edition <code>PNEdit</code> 
     * @return <code>double</code> score of the net with the given edition
     */
    public double score(ProbNet probNet, int[][] cases, PNEdit edition) {
        
        if(probNet != this.probNet || cases != this.cases)
        {
            init(probNet, cases);
            updateCache(probNet, cases);
        }        
        
        double newScore = 0;
        
        Class<?> pNEditClass = edition.getClass();
        if (pNEditClass == AddLinkEdit.class) {
            newScore=score((AddLinkEdit) edition, false);
        }
        else if (pNEditClass == RemoveLinkEdit.class){
            newScore=score((RemoveLinkEdit) edition, false);
        }
        else{
        	newScore = score ((InvertLinkEdit) edition, false);
        }
        return newScore;
    }
    

    /**
     * Scores the associated network with the link given in the received 
     * edition added. We only have to recalculate the score 
     * of the destination node. If an undoable edit happened (that is, if
     * parameter change is true) we update the entropy and dimension of the
     * destination node and the net.
     * @param edition <code>AddLinkEdit</code> 
     * @param change <code>boolean</code> indicates wheter the edition is 
     * definitive (UndoableEditHappend called this method) or not.
     * @return <code>double</code> score of the net with the given edition
     * @throws openmarkov.exceptions.NotEnoughMemoryException
     */
    public double score(AddLinkEdit edition, boolean change) {
        
        ProbNode destinationNode = probNet.getProbNode(edition.getVariable2());
        ProbNode originNode = probNet.getProbNode(edition.getVariable1());
        double lastNodeScore;
        double newNodeScore;
        
        lastNodeScore = cachedNodeScores.get(destinationNode.getName());
        newNodeScore = scoreNode(destinationNode, originNode, false);
        
        /*If change is true it's because we have to update the probNet values
         * and store the node dimension and entropy to avoid repeating the
         * calculations */
        if (change){
            cachedNodeScores.put (destinationNode.getName (),
                                  new Double (newNodeScore));
        }
        
        return newNodeScore - lastNodeScore;
    }

    /**
     * Scores the associated network with the link given in the received 
     * edition removed. We only have to recalculate the score 
     * of the destination node. If an undoable edit happened (that is, if
     * parameter change is true) we update the entropy and dimension of the
     * destination node and the net.
     * @param edition <code>AddLinkEdit</code> 
     * @param change <code>boolean</code> indicates wheter the edition is 
     * definitive (UndoableEditHappend called this method) or not.
     * @return <code>double</code> score of the net with the given edition
     * @throws openmarkov.exceptions.NotEnoughMemoryException
     */
    protected double score(RemoveLinkEdit edition, boolean change) {
        ProbNode destinationNode = probNet.getProbNode(
                edition.getVariable2());
        ProbNode originNode = probNet.getProbNode(edition.getVariable1());
        double lastNodeScore;
        double newNodeScore;
        
        lastNodeScore = cachedNodeScores.get(destinationNode.getName());
        newNodeScore = scoreNodeRemovingLink(destinationNode, originNode, false);
        
        /*If change is true it's because we have to update the probNet values
         * and store the node dimension and entropy to avoid repeating the
         * calculations */
        if (change){
            cachedNodeScores.put(destinationNode.getName(), 
                    new Double(newNodeScore));
        }
        
        return newNodeScore - lastNodeScore;
    }
    
    /**
     * Scores the associated network with the link given in the received 
     * edition inverted. We have to recalculate the scores 
     * of the destination nodes before and after the inversion. If an undoable 
     * edit happened (that is, if parameter change is true) we update the 
     * entropy and dimension of the destination node and the net.
     * @param edition <code>AddLinkEdit</code> 
     * @param change <code>boolean</code> indicates whether the edition is 
     * definitive (UndoableEditHappend called this method) or not.
     * @return <code>double</code> score of the net with the given edition
     * @throws openmarkov.exceptions.NotEnoughMemoryException
     */
    protected double score(InvertLinkEdit edition, boolean change) {
        ProbNode initialDestinationNode = probNet.getProbNode (edition.getVariable2 ());
        ProbNode initialOriginNode = probNet.getProbNode (edition.getVariable1 ());
        double lastNodeScore;
        double newNodeScore;
        double result;
        lastNodeScore = cachedNodeScores.get (initialDestinationNode.getName ());
        newNodeScore = scoreNodeRemovingLink (initialDestinationNode,
                                              initialOriginNode, false);
        /*
         * If change is true it's because we have to update the probNet values
         * and store the node dimension and entropy to avoid repeating the
         * calculations
         */
        if (change)
        {
            cachedNodeScores.put (initialDestinationNode.getName (),
                                  new Double (newNodeScore));
        }
        result = newNodeScore - lastNodeScore;
        lastNodeScore = cachedNodeScores.get (((ProbNode) initialOriginNode).getName ());
        newNodeScore = scoreNode (initialOriginNode, initialDestinationNode,
                                  false);
        /*
         * If change is true it's because we have to update the probNet values
         * and store the node dimension and entropy to avoid repeating the
         * calculations
         */
        if (change)
        {
            cachedNodeScores.put (initialOriginNode.getName (),
                                  new Double (newNodeScore));
        }
        result += (newNodeScore - lastNodeScore);
        return result;
    }
    
    /**
     * Scores the given node with the new parent given.
     * @param node <code>ProbNode</code>
     * @param extraParent <code>ProbNode</code>
     * @param change <code>boolean</code> indicates whether the edition is
     *            definitive (UndoableEditHappend called this method) or not.
     * @return <code>double</code> score of the node with the given parent
     * @throws openmarkov.exceptions.NotEnoughMemoryException
     */
    protected double scoreNode (ProbNode node,
                                ProbNode extraParent,
                                boolean change)
    {
        int numStates = ((Variable) node.getVariable ()).getNumStates ();
        int parentsConfigurations = 1;
        double nodeScore = 0;
        double n_ij;
        double n_ijk;
        int position = 0;
        double[] freq = null;
        if (extraParent != null)
        {
            parentsConfigurations *= ((Variable) extraParent.getVariable ()).getNumStates ();
        }
        for (ProbNode parent : ProbNet.getProbNodesOfNodes (node.getNode ().getParents ()))
        {
            parentsConfigurations *= ((Variable) parent.getVariable ()).getNumStates ();
        }
        freq = FrequencyCalculator.absoluteExtraParent (probNet, cases, node,
                                                        extraParent).getValues ();
        for (int j = 0; j < parentsConfigurations; j++)
        {
            n_ij = 0;
            // k-th state of the node
            for (int k = 0; k < numStates; k++)
            {
                if (alpha + freq[position] != 0)
                {
                    n_ijk = freq[position];
                    n_ij += n_ijk + alpha;
                    nodeScore += (MathUtils.lnGamma (alpha + n_ijk));
                }
                position++;
            }
            if (n_ij != 0) 
                nodeScore -= MathUtils.lnGamma (n_ij);
            if (alpha != 0)
            {
                nodeScore += MathUtils.lnGamma (numStates * alpha);
                nodeScore -= numStates * MathUtils.lnGamma (alpha);
            }
        }
        /* Store the entropy of the node to avoid repeating the calculations */
        if (change)
        {
            cachedNodeScores.put (node.getName (), new Double (nodeScore));
        }
        return nodeScore;
    }

    /**
     * Scores the given node without the removed parent given.
     * @param node <code>ProbNode</code>
     * @param removedParent <code>ProbNode</code>
     * @param change <code>boolean</code> indicates whether the edition is
     *            definitive (UndoableEditHappend called this method) or not.
     * @return <code>double</code> score of the node without the given parent
     * @throws openmarkov.exceptions.NotEnoughMemoryException
     */
    protected double scoreNodeRemovingLink (ProbNode node,
                                            ProbNode removedParent,
                                            boolean change)
    {
        int numStates = ((Variable) node.getVariable ()).getNumStates ();
        double nodeScore = 0;
        double n_ij;
        double n_ijk;
        int position = 0;
        double[] freq = null;

        freq = FrequencyCalculator.absoluteRemovedParent (probNet, cases, node,
                                                          removedParent).getValues ();
        
        // j-th configuration of the parents
        while (position < freq.length)
        {
            n_ij = 0;
            // k-th state of the node
            for (int k = 0; k < numStates; k++)
            {
                if (alpha + freq[position] != 0)
                {
                    n_ijk = freq[position];
                    n_ij += n_ijk;
                    nodeScore += (MathUtils.lnGamma (alpha + n_ijk));
                }
                position++;
            }
            if (n_ij + (numStates * alpha) != 0) nodeScore -= MathUtils.lnGamma (n_ij
                                                                                 + (numStates * alpha));
            if (alpha != 0)
            {
                nodeScore += MathUtils.lnGamma (numStates * alpha);
                nodeScore -= numStates * MathUtils.lnGamma (alpha);
            }
        }
        /* Store the entropy of the node to avoid repeating the calculations */
        if (change)
        {
            cachedNodeScores.put (node.getName (), new Double (nodeScore));
        }
        return nodeScore;
    }
    
    /** An undoable edit will happen.
     * @param event <code>UndoableEditEvent</code> that will happen
     */
    public void undoableEditWillHappen(PNUndoableEditEvent event){
    }
    
    /** 
     * An undoable edit happened. We have to update the copy of the net and
     * score this new net.
     * @param event <code>UndoableEditEvent</code> that happened
     */
    public void undoableEditHappened(UndoableEditEvent event) {
        
        UndoableEdit pNEdit = event.getEdit();
        Class<?> pNEditClass = ((PNEdit)pNEdit).getClass();

        try{
            if (pNEditClass == AddLinkEdit.class) {
                cachedScore = score((AddLinkEdit) pNEdit, true);
            }
            else if (pNEditClass == RemoveLinkEdit.class) {
                cachedScore = score((RemoveLinkEdit) pNEdit, true);
            } 
            else if (pNEditClass == InvertLinkEdit.class){
            	cachedScore = score((InvertLinkEdit) pNEdit, true);
            }
        } catch (Exception e){
            e.printStackTrace();
        } 
    }

	public void undoEditHappened(PNUndoableEditEvent event) {
		// TODO Auto-generated method stub
		
	}
	
	/**
	 * Computes and fills cached data
	 * @param probNet
	 * @param cases
	 */
    private void updateCache(ProbNet probNet, int[][] cases)
    {
        cachedScore = 0;
        for (ProbNode node : probNet.getProbNodes()){
            cachedScore += scoreNode(node, null, true);
        }        
    }
}
