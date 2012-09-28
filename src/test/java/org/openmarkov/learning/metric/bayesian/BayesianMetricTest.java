/*
* Copyright 2011 CISIAD, UNED, Spain
*
* Licensed under the European Union Public Licence, version 1.1 (EUPL)
*
* Unless required by applicable law, this code is distributed
* on an "AS IS" basis, WITHOUT WARRANTIES OF ANY KIND.
*/

package org.openmarkov.learning.metric.bayesian;

import static org.junit.Assert.assertEquals;

import java.util.ArrayList;

import org.junit.Before;
import org.junit.Test;
import org.openmarkov.core.action.AddLinkEdit;
import org.openmarkov.core.action.InvertLinkEdit;
import org.openmarkov.core.action.RemoveLinkEdit;
import org.openmarkov.core.exception.NotEnoughMemoryException;
import org.openmarkov.core.exception.ProbNodeNotFoundException;
import org.openmarkov.core.io.database.CaseDatabase;
import org.openmarkov.core.model.network.NodeType;
import org.openmarkov.core.model.network.ProbNet;
import org.openmarkov.core.model.network.Variable;
import org.openmarkov.io.database.elvira.ElviraDataBaseIO;


public class BayesianMetricTest {
	
	ProbNet probNet;
	
	int[][] cases;
	
	BayesianMetric metric;
	
	private double alpha = 0.5;
	
	private String dbFilename = "/learnTestDataBase.dbc";
	
	private final double maxError = 1E-6;
	
	@Before
	public void setUp() throws Exception {
        ElviraDataBaseIO databaseIO = new ElviraDataBaseIO ();
        CaseDatabase database = databaseIO.load(getClass().getResource (dbFilename).getFile ());
        cases = database.getCases ();
        probNet = new ProbNet ();
        for(Variable variable : database.getVariables ())
        {
            probNet.addVariable (variable, NodeType.CHANCE);
        }
        
        ArrayList<Integer> variableIndex = new ArrayList<Integer>();
        for (int i = 0; i < probNet.getNumNodes(); i++){
            variableIndex.add(new Integer(i));
        }
        
        metric = new BayesianMetric(alpha);
        metric.init (probNet, cases);

	}

	@Test
	public void testScores() {
		double score = metric.score();
		assertEquals(score, -4003.30495017, maxError);
	}

	@Test
	public void testScoreLinkAdded() throws NotEnoughMemoryException, 
			ProbNodeNotFoundException {
		AddLinkEdit edition = new AddLinkEdit(probNet, 
				probNet.getVariable("E"), probNet.getVariable("D"), true);
		double score = metric.score(edition);
		assertEquals(score, 257.74000879, maxError);
	}

	@Test
	public void testScoreLinkInverted() throws Exception {
		AddLinkEdit auxiliarEdition = new AddLinkEdit(probNet,
				probNet.getVariable("E"), probNet.getVariable("D"), true);

		probNet.doEdit (auxiliarEdition);
        
		InvertLinkEdit edition = new InvertLinkEdit(probNet, 
				probNet.getVariable("E"), probNet.getVariable("D"), true);
		double score = metric.score(edition);
		assertEquals(score, -0.00626448, maxError);
	}
	
	@Test
	public void testScoreLinkRemoved() throws Exception {
		AddLinkEdit auxiliarEdition = new AddLinkEdit(probNet, 
				probNet.getVariable("D"), probNet.getVariable("E"), true);
		
		probNet.doEdit (auxiliarEdition);
        
		RemoveLinkEdit edition = new RemoveLinkEdit(probNet, 
				probNet.getVariable("D"), probNet.getVariable("E"), true);
		double score = metric.score(edition);
		assertEquals(score, -257.73374431, maxError);
	}
}
